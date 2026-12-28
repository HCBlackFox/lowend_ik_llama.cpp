#include "llama-mmap.h"

#include "llama-impl.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>
#include <climits>
#include <stdexcept>
#include <cerrno>
#include <algorithm>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
            #include <fcntl.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #ifndef PATH_MAX
        #define PATH_MAX MAX_PATH
    #endif
    #include <io.h>
    #include <fcntl.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

// TODO: consider moving to llama-impl.h if needed in more places
#if defined(_WIN32)
static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}
#endif

// llama_file

struct llama_file::impl {
#if defined(_WIN32)
    HANDLE fp_win32;
    std::string GetErrorMessageWin32(DWORD error_code) const {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        return ret;
    }

    impl(const char * fname, const char * mode) : path(fname), mode(mode) {
        fp = NULL;
        const char * rnd_env = std::getenv("GGML_WIN_MMAP_RANDOM");
        const bool want_random = (rnd_env != nullptr && std::atoi(rnd_env) != 0 &&
                                  mode != nullptr && mode[0] == 'r' && std::strchr(mode, '+') == nullptr);
        if (want_random) {
            HANDLE h = CreateFileA(fname, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
            if (h != INVALID_HANDLE_VALUE) {
                int fd = _open_osfhandle((intptr_t)h, _O_RDONLY | _O_BINARY);
                if (fd != -1) {
                    fp = _fdopen(fd, "rb");
                    if (fp == NULL) {
                        _close(fd);
                    }
                } else {
                    CloseHandle(h);
                }
            }
        }
        if (fp == NULL) {
            fp = ggml_fopen(fname, mode);
        }
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname, strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    void read_raw(void * ptr, size_t len) const {
        size_t bytes_read = 0;
        while (bytes_read < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_read, 64*1024*1024);
            DWORD chunk_read = 0;
            BOOL result = ReadFile(fp_win32, reinterpret_cast<char*>(ptr) + bytes_read, chunk_size, &chunk_read, NULL);
            if (!result) {
                throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_read < chunk_size || chunk_read == 0) {
                throw std::runtime_error("unexpectedly reached end of file");
            }

            bytes_read += chunk_read;
        }
    }

    uint32_t read_u32() const {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, 64*1024*1024);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    std::string path;

    ~impl() {
        if (fp) {
            std::fclose(fp);
        }
    }
#else
    impl(const char * fname, const char * mode) : path(fname), mode(mode) {
        fp = ggml_fopen(fname, mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname, strerror(errno)));
        }
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
// TODO: this ifdef is never true?
#ifdef _WIN32
        __int64 ret = _ftelli64(fp);
#else
        long ret = std::ftell(fp);
#endif
        if (ret == -1) {
            throw std::runtime_error(format("ftell error: %s", strerror(errno)));
        }

        return (size_t) ret;
    }

    void seek(size_t offset, int whence) const {
// TODO: this ifdef is never true?
#ifdef _WIN32
        int ret = _fseeki64(fp, (__int64) offset, whence);
#else
        int ret = std::fseek(fp, (long) offset, whence);
#endif
        if (ret != 0) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw(void * ptr, size_t len) const {
        if (len == 0) {
            return;
        }
        errno = 0;
        std::size_t ret = std::fread(ptr, len, 1, fp);
        if (ferror(fp)) {
            throw std::runtime_error(format("read error: %s", strerror(errno)));
        }
        if (ret != 1) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
    }

    uint32_t read_u32() const {
        uint32_t ret;
        read_raw(&ret, sizeof(ret));
        return ret;
    }

    void write_raw(const void * ptr, size_t len) const {
        if (len == 0) {
            return;
        }
        errno = 0;
        size_t ret = std::fwrite(ptr, len, 1, fp);
        if (ret != 1) {
            throw std::runtime_error(format("write error: %s", strerror(errno)));
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }
    std::string path;

    ~impl() {
        if (fp) {
            std::fclose(fp);
        }
    }
#endif

    FILE * fp;
    size_t size;
    std::string mode;
};

llama_file::llama_file(const char * fname, const char * mode) : pimpl(std::make_unique<impl>(fname, mode)) {}
llama_file::~llama_file() = default;

std::unique_ptr<llama_file> llama_file::clone() const {
    //can only clone readable file pointers without truncating.
    GGML_ASSERT(!pimpl->mode.empty() && pimpl->mode[0] == 'r'
                && pimpl->mode.find('+') == std::string::npos);
    return std::make_unique<llama_file>(pimpl->path.c_str(), pimpl->mode.c_str());
}


size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

int llama_file::file_id() const {
#ifdef _WIN32
    return _fileno(pimpl->fp);
#else
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
#endif
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void llama_file::read_raw(void * ptr, size_t len) const { pimpl->read_raw(ptr, len); }

uint32_t llama_file::read_u32() const { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

// llama_mmap

struct llama_mmap::impl {
#ifdef _POSIX_MAPPED_FILES
    std::vector<std::pair<size_t, size_t>> mapped_fragments;

    impl(struct llama_file * file, size_t prefetch, bool numa, [[maybe_unused]] bool use_thp) {
        size = file->size();
        int fd = file->file_id();
        int flags = MAP_SHARED;
        if (numa) { prefetch = 0; }
#ifdef __linux__
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        if (prefetch) { flags |= MAP_POPULATE; }
        if (use_thp) {
            size_t huge = get_default_huge_page_size();
            size_t aligned_size = huge*((file->size() + huge - 1)/huge);
            addr = mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
            if (addr != MAP_FAILED) {
                printf("%s: using THP with page size %zu MiB ", __func__, huge/(1024*1024));
                fflush(stdout);
                size_t tot = 0;
                while (tot < file->size()) {
                    auto n_read = pread(fd, static_cast<char*>(addr) + tot, file->size() - tot, tot);
                    if (n_read < 0) throw std::runtime_error(format("Reading into mapped huge pages failed at %zu (%s)", tot, strerror(errno)));
                    printf(".");  fflush(stdout);
                    tot += n_read;
                }
                printf(" done\n");
                mapped_fragments.emplace_back(0, aligned_size);
                mapped_page_size = huge;
                return;
            }
            else {
                fprintf(stderr, "%s: mmap with huge page size %zu MiB failed (%s)\n", __func__, huge/(1024*1024), strerror(errno));
            }
        }
#endif
        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }

        if (prefetch > 0) {
            if (posix_madvise(addr, std::min(file->size(), prefetch), POSIX_MADV_WILLNEED)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_WILLNEED) failed: %s\n",
                        strerror(errno));
            }
        }
        if (numa) {
            if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_RANDOM) failed: %s\n",
                        strerror(errno));
            }
        }

        mapped_fragments.emplace_back(0, file->size());
        ggml_backend_dio_register_mapping(addr, size, file->get_path().c_str());
    }

#ifdef __linux__
    static int get_default_huge_page_size() {
        int pg_size = 2048;
        std::ifstream in("/proc/meminfo");
        if (in) {
            std::string line;
            while (true) {
                std::getline(in, line);
                if (in.fail()) break;
                if (auto pos = line.find("Hugepagesize:"); pos != std::string::npos) {
                    std::istringstream str(line.data() + pos + 13);
                    int aux;
                    str >> aux;
                    if (!str.fail()) pg_size = aux;
                    break;
                }
            }
        }
        return pg_size * 1024;
    }
#endif


    static void align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

    void dontneed_fragment(size_t first, size_t last) {
        int page_size = mapped_page_size > 0 ? mapped_page_size : sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last >= first);

#ifdef __linux__
        if (madvise((uint8_t *) addr + first, len, MADV_DONTNEED)) {
            LLAMA_LOG_WARN("warning: madvise(..., MADV_DONTNEED) failed: %s\n", strerror(errno));
        }
#endif
    }

    void random_fragment(size_t first, size_t last) {
        int page_size = mapped_page_size > 0 ? mapped_page_size : sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        if (int err = posix_madvise((uint8_t *) addr + first, len, POSIX_MADV_RANDOM)) {
            LLAMA_LOG_WARN("warning: posix_madvise(..., POSIX_MADV_RANDOM) failed: %s\n", strerror(err));
        }
    }

    void prefetch_fragment(size_t first, size_t last) {
        int page_size = mapped_page_size > 0 ? mapped_page_size : sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        if (posix_madvise((uint8_t *) addr + first, len, POSIX_MADV_WILLNEED)) {
            LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_WILLNEED) failed: %s\n",
                    strerror(errno));
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        int page_size = mapped_page_size > 0 ? mapped_page_size : sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last > first);

        void * next_page_start = (uint8_t *) addr + first;

        if (munmap(next_page_start, len)) {
            LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
        }

        std::vector<std::pair<size_t, size_t>> new_mapped_fragments;
        for (const auto & frag : mapped_fragments) {
            if (frag.first < first && frag.second > last) {
                new_mapped_fragments.emplace_back(frag.first, first);
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first < first && frag.second > first) {
                new_mapped_fragments.emplace_back(frag.first, first);
            } else if (frag.first < last && frag.second > last) {
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first >= first && frag.second <= last) {
            } else {
                new_mapped_fragments.push_back(frag);
            }
        }
        mapped_fragments = std::move(new_mapped_fragments);
    }

    ~impl() {
        ggml_backend_prefetch_unregister_mapping(addr);
        ggml_backend_dio_unregister_mapping(addr);
        for (const auto & frag : mapped_fragments) {
            if (munmap((char *) addr + frag.first, frag.second - frag.first)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
    }
#elif defined(_WIN32)
#if _WIN32_WINNT >= 0x602
    static auto win_prefetch_fn() {
        static const auto fn = reinterpret_cast<decltype(&PrefetchVirtualMemory)>(
                GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
        return fn;
    }
#endif

    impl(struct llama_file * file, size_t prefetch, bool numa, [[maybe_unused]] bool use_thp) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();
        CloseHandle(hMapping);

        if (addr == NULL) {
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        ggml_backend_dio_register_mapping(addr, size, file->get_path().c_str());

        if (prefetch > 0) {
#if _WIN32_WINNT >= 0x602
            if (auto pPrefetchVirtualMemory = win_prefetch_fn()) {
                WIN32_MEMORY_RANGE_ENTRY range;
                range.VirtualAddress = addr;
                range.NumberOfBytes = (SIZE_T) std::min(size, prefetch);
                if (!pPrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
#else
            LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
        }
    }

    static size_t win_page_size() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    static void win_align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

    void dontneed_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    void random_fragment(size_t first, size_t last) {
        // No Windows MADV_RANDOM equivalent; demand paging fetches on touch only.
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    void prefetch_fragment(size_t first, size_t last) {
        // Warm [first,last) only; deferred/VRAM-bound weights stream on demand.
        const size_t page_size = win_page_size();
        win_align_range(&first, &last, page_size);
        const size_t len = last - first;

        if (len == 0) {
            return;
        }

#if _WIN32_WINNT >= 0x602
        if (auto pPrefetchVirtualMemory = win_prefetch_fn()) {
            WIN32_MEMORY_RANGE_ENTRY range;
            range.VirtualAddress = (uint8_t *) addr + first;
            range.NumberOfBytes = (SIZE_T) len;
            if (!pPrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0)) {
                LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
#else
        LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    ~impl() {
        stop_ple_prefetch_worker();
        ggml_backend_dio_unregister_mapping(addr);
        if (!UnmapViewOfFile(addr)) {
            LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    impl(struct llama_file * file, size_t prefetch, bool numa, [[maybe_unused]] bool use_thp) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);

        throw std::runtime_error("mmap not supported");
    }

    void dontneed_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }

    void random_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }

    void prefetch_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

#if defined(_POSIX_MAPPED_FILES) && (defined(__linux__) || defined(__APPLE__))
    void prefetch_rows(void * data, size_t stride, int64_t rows, const int32_t * ids, int n) const {
        if (is_anonymous() || n <= 0) {
            return;
        }
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= rows) {
                continue;
            }
            const uintptr_t a     = (uintptr_t) data + ids[i] * stride;
            const uintptr_t first = a & ~(uintptr_t) (page - 1);
            const uintptr_t last  = (a + stride + page - 1) & ~(uintptr_t) (page - 1);
            posix_madvise((void *) first, last - first, POSIX_MADV_WILLNEED);
        }
    }
#elif defined(_WIN32) && !defined(_POSIX_MAPPED_FILES)
    struct win_mem_range_t {
        PVOID  VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    using fn_prefetch_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, win_mem_range_t *, ULONG);

    mutable std::mutex                   ple_pf_mtx;
    mutable std::condition_variable      ple_pf_cv;
    mutable std::thread                  ple_pf_thread;
    mutable bool                         ple_pf_stop = false;
    mutable std::vector<win_mem_range_t> ple_pf_pending;

    void stop_ple_prefetch_worker() const {
        {
            std::lock_guard<std::mutex> lk(ple_pf_mtx);
            if (!ple_pf_thread.joinable()) {
                return;
            }
            ple_pf_stop = true;
            ple_pf_pending.clear();
        }
        ple_pf_cv.notify_one();
        ple_pf_thread.join();
    }

    static void build_sorted_page_ranges(
            void * data, size_t stride, int64_t rows, const int32_t * ids, int n,
            std::vector<win_mem_range_t> & out) {
        out.clear();
        if (n <= 0) {
            return;
        }
        constexpr uintptr_t kPageMask = ~(uintptr_t) 4095;
        constexpr size_t    kPageSize = 4096;
        thread_local std::vector<std::pair<uintptr_t, uintptr_t>> spans;
        spans.clear();
        spans.reserve((size_t) n);
        const uintptr_t base = (uintptr_t) data;
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= 0 && ids[i] < rows) {
                const uintptr_t a = base + (uintptr_t) ((size_t) ids[i] * stride);
                const uintptr_t p0 = a & kPageMask;
                const uintptr_t p1 = (a + stride + kPageSize - 1) & kPageMask;
                spans.emplace_back(p0, p1);
            }
        }
        if (spans.empty()) {
            return;
        }
        std::sort(spans.begin(), spans.end(),
                [](const std::pair<uintptr_t, uintptr_t> & x, const std::pair<uintptr_t, uintptr_t> & y) {
                    return x.first < y.first;
                });
        out.reserve(spans.size());
        uintptr_t cur_s = spans[0].first;
        uintptr_t cur_e = spans[0].second;
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].first <= cur_e) {
                if (spans[i].second > cur_e) {
                    cur_e = spans[i].second;
                }
            } else {
                out.push_back({(PVOID) cur_s, (SIZE_T) (cur_e - cur_s)});
                cur_s = spans[i].first;
                cur_e = spans[i].second;
            }
        }
        out.push_back({(PVOID) cur_s, (SIZE_T) (cur_e - cur_s)});
    }

    void prefetch_rows(void * data, size_t stride, int64_t rows, const int32_t * ids, int n) const {
        static const int ple_pf = []() {
            const char * e = std::getenv("GGML_WIN_PLE_PREFETCH");
            return (e != nullptr) ? std::atoi(e) : 2;
        }();
        if (ple_pf <= 0 || n <= 0) {
            return;
        }
        static const fn_prefetch_t prefetch = reinterpret_cast<fn_prefetch_t>(
                GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
        if (!prefetch) {
            return;
        }
        thread_local std::vector<win_mem_range_t> staging;
        build_sorted_page_ranges(data, stride, rows, ids, n, staging);
        if (staging.empty()) {
            return;
        }
        if (ple_pf == 1) {
            // Legacy synchronous PrefetchVirtualMemory on calling thread
            prefetch(GetCurrentProcess(), (ULONG_PTR) staging.size(), staging.data(), 0);
            return;
        }
        // Async background worker (GGML_WIN_PLE_PREFETCH=2, default):
        // Overlaps concurrent QD=N SSD reads with Layer 0 compute before Layer 1 PLE GET_ROWS runs.
        {
            std::lock_guard<std::mutex> lk(ple_pf_mtx);
            if (!ple_pf_thread.joinable()) {
                ple_pf_stop = false;
                ple_pf_thread = std::thread([this]() {
                    std::vector<win_mem_range_t> work;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> ulk(ple_pf_mtx);
                            ple_pf_cv.wait(ulk, [this]() { return ple_pf_stop || !ple_pf_pending.empty(); });
                            if (ple_pf_stop) {
                                return;
                            }
                            work.swap(ple_pf_pending);
                            ple_pf_pending.clear();
                        }
                        if (!work.empty()) {
                            prefetch(GetCurrentProcess(), (ULONG_PTR) work.size(), work.data(), 0);
                            work.clear();
                        }
                    }
                });
            }
            ple_pf_pending.swap(staging);
        }
        ple_pf_cv.notify_one();
    }
#else
    void prefetch_rows(void *, size_t, int64_t, const int32_t *, int) const {}
#endif

    // set only when the huge-page mapping succeeded, which is the anonymous case
    bool is_anonymous() const { return mapped_page_size > 0; }

    void * addr;
    size_t size;
    size_t mapped_page_size = 0;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa, bool use_thp) :
    pimpl(std::make_unique<impl>(file, prefetch, numa, use_thp)) {}
llama_mmap::~llama_mmap() = default;

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }
bool llama_mmap::is_anonymous() const { return pimpl->is_anonymous(); }

void llama_mmap::dontneed_fragment(size_t first, size_t last) { pimpl->dontneed_fragment(first, last); }
void llama_mmap::random_fragment(size_t first, size_t last) { pimpl->random_fragment(first, last); }
void llama_mmap::prefetch_fragment(size_t first, size_t last) { pimpl->prefetch_fragment(first, last); }
void llama_mmap::prefetch_rows(void * data, size_t stride, int64_t rows, const int32_t * ids, int n) const {
    pimpl->prefetch_rows(data, stride, rows, ids, n);
}
void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mmap::SUPPORTED  = true;
#else
const bool llama_mmap::SUPPORTED  = false;
#endif

// llama_mlock

struct llama_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * addr, size_t size) const {
        if (!mlock(addr, size)) {
            return true;
        }

#ifdef __APPLE__
#define MLOCK_SUGGESTION \
        "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
        "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
#else
#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
#endif

        char* errmsg = std::strerror(errno);
        bool suggest = (errno == ENOMEM);
#if defined(TARGET_OS_VISION) || defined(TARGET_OS_TV) || defined(_AIX)
        // visionOS/tvOS don't support RLIMIT_MEMLOCK
        // Skip resource limit checks on visionOS/tvOS
        suggest = false;
#else
        struct rlimit lock_limit;
        if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
            suggest = false;
        }
        if (suggest && (lock_limit.rlim_max > lock_limit.rlim_cur + size)) {
            suggest = false;
        }
#endif

        LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }

    static void raw_unlock(void * addr, size_t size) {
        if (munlock(addr, size)) {
            LLAMA_LOG_WARN("warning: failed to munlock buffer: %s\n", std::strerror(errno));
        }
    }
#elif defined(_WIN32)
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        LLAMA_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    impl() : addr(NULL), size(0), failed_already(false) {}

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            if (raw_lock((uint8_t *) addr + size, target_size - size)) {
                size = target_size;
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t size;

    bool failed_already;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mlock::SUPPORTED = true;
#else
const bool llama_mlock::SUPPORTED = false;
#endif

size_t llama_path_max() {
    return PATH_MAX;
}

const std::string & llama_file::get_path() const { return pimpl->path; }

#if defined(_WIN32)
static void llama_win_enable_priv_mlock(const char * name) {
    HANDLE tok = NULL;
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
        TOKEN_PRIVILEGES tp = {};
        if (LookupPrivilegeValueA(NULL, name, &tp.Privileges[0].Luid)) {
            tp.PrivilegeCount = 1;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            AdjustTokenPrivileges(tok, FALSE, &tp, 0, NULL, NULL);
        }
        CloseHandle(tok);
    }
}

void llama_win_selective_mlock(const std::vector<llama_win_mlock_range> & ranges, const char * env_spec) {
    if (!env_spec || env_spec[0] == '\0' || std::strcmp(env_spec, "0") == 0) {
        return;
    }

    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return;
    }

    const size_t total_mib = (size_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
    const size_t avail_mib_start = (size_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));

    // Always preserve >= 2,200 MiB of total physical RAM unlocked and >= 1,600 MiB live available RAM
    // (KV + per-step + compute 2 MiB Large Page buffers allocated right after load need ~500 MiB,
    // plus >= 1,100 MiB headroom for OS & cold-tail Standby experts).
    const size_t hard_cap_mib = (total_mib > 2200) ? (total_mib - 2200) : 0;
    const size_t live_floor_mib = 1600;

    size_t budget_mib = 0;
    if (std::strcmp(env_spec, "auto") == 0 || std::strcmp(env_spec, "AUTO") == 0) {
        budget_mib = (avail_mib_start > live_floor_mib) ? (avail_mib_start - live_floor_mib) : 0;
    } else {
        long long parsed = std::atoll(env_spec);
        if (parsed <= 0) return;
        budget_mib = (size_t)parsed;
    }
    if (budget_mib > hard_cap_mib) budget_mib = hard_cap_mib;
    if (budget_mib < 64) {
        LLAMA_LOG_WARN("win_mlock: skipped (avail=%zu MiB, budget=%zu MiB)\n", avail_mib_start, budget_mib);
        return;
    }

    llama_win_enable_priv_mlock("SeLockMemoryPrivilege");
    llama_win_enable_priv_mlock("SeIncreaseQuotaPrivilege");

    // Step working-set minimum down from safely below available RAM until Windows accepts it.
    // Requesting min_ws > avail_phys fails immediately with err=1450 (ERROR_NO_SYSTEM_RESOURCES).
    size_t ws_min_mib = std::min(budget_mib + 256, (avail_mib_start > 768) ? (avail_mib_start - 768) : 0);
    BOOL ws_ok = FALSE;
    DWORD ws_err = 0;
    while (ws_min_mib >= 256) {
        const SIZE_T req_min_ws = (SIZE_T)(ws_min_mib * 1024ULL * 1024ULL);
        const SIZE_T req_max_ws = req_min_ws + (SIZE_T)(1024ULL * 1024ULL * 1024ULL);
        ws_ok = SetProcessWorkingSetSizeEx(GetCurrentProcess(), req_min_ws, req_max_ws, QUOTA_LIMITS_HARDWS_MIN_ENABLE);
        if (!ws_ok) {
            ws_ok = SetProcessWorkingSetSize(GetCurrentProcess(), req_min_ws, req_max_ws);
        }
        if (ws_ok) {
            break;
        }
        ws_err = GetLastError();
        if (ws_min_mib <= 512) break;
        ws_min_mib -= 512;
    }
    if (!ws_ok) {
        LLAMA_LOG_WARN("win_mlock: SetProcessWorkingSetSize failed (last_err=%lu) - run as Administrator for full RAM lock\n",
                (unsigned long)ws_err);
    } else {
        const size_t max_lock_for_ws = (ws_min_mib > 384) ? (ws_min_mib - 384) : 0;
        if (budget_mib > max_lock_for_ws) budget_mib = max_lock_for_ws;
        LLAMA_LOG_INFO("win_mlock: approved working-set min=%zu MiB -> lock budget=%zu MiB\n", ws_min_mib, budget_mib);
    }
    const size_t budget_bytes = budget_mib * 1024ULL * 1024ULL;

    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    const uintptr_t page = (uintptr_t)si.dwPageSize;

    // Coalesce page-aligned [p0, p1) intervals per priority bucket to avoid redundant locks and small faults
    struct aligned_seg { uintptr_t p0, p1; int prio; };
    std::vector<aligned_seg> segs;
    segs.reserve(ranges.size());
    for (const auto & r : ranges) {
        if (!r.ptr || r.len == 0) continue;
        uintptr_t p0 = ((uintptr_t)r.ptr) & ~(page - 1);
        uintptr_t p1 = (((uintptr_t)r.ptr) + r.len + page - 1) & ~(page - 1);
        if (p1 > p0) segs.push_back({ p0, p1, r.prio });
    }
    std::sort(segs.begin(), segs.end(), [](const aligned_seg & a, const aligned_seg & b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        return a.p0 < b.p0;
    });
    std::vector<aligned_seg> merged;
    merged.reserve(segs.size());
    for (const auto & s : segs) {
        if (!merged.empty() && merged.back().prio == s.prio && s.p0 <= merged.back().p1) {
            if (s.p1 > merged.back().p1) merged.back().p1 = s.p1;
        } else {
            merged.push_back(s);
        }
    }

    size_t locked_bytes = 0;
    size_t locked_by_prio[6] = { 0, 0, 0, 0, 0, 0 };
    size_t skipped_lp_bytes = 0;
    size_t since_mem_check = 0;
    bool stopped_quota = false;
    bool stopped_floor = false;
    DWORD last_err = 0;

    constexpr size_t CHUNK = 16ULL * 1024ULL * 1024ULL;
    for (const auto & r : merged) {
        if (locked_bytes >= budget_bytes || stopped_quota || stopped_floor) break;

        uintptr_t cur = r.p0;
        const uintptr_t p1 = r.p1;

        while (cur < p1 && locked_bytes < budget_bytes) {
            // Respect OS allocation boundaries (VirtualLock fails with err=87 across different AllocationBase
            // or on MEM_LARGE_PAGES regions, which are already permanently non-pageable in RAM).
            MEMORY_BASIC_INFORMATION mbi = {};
            if (VirtualQuery((LPCVOID)cur, &mbi, sizeof(mbi)) == 0 || mbi.State != MEM_COMMIT) {
                cur = (mbi.RegionSize > 0) ? ((uintptr_t)mbi.BaseAddress + mbi.RegionSize) : p1;
                continue;
            }
            const uintptr_t reg_end = (uintptr_t)mbi.BaseAddress + mbi.RegionSize;
            const uintptr_t seg_end = std::min(p1, reg_end);
            size_t rem_range = (seg_end > cur) ? (size_t)(seg_end - cur) : 0;
            size_t rem_budget = budget_bytes - locked_bytes;
            size_t step = std::min({ rem_range, rem_budget, CHUNK });
            step = (step / page) * page;
            if (step == 0) {
                cur = seg_end;
                continue;
            }

            if (!VirtualLock((LPVOID)cur, step)) {
                DWORD err = GetLastError();
                if (err == ERROR_INVALID_PARAMETER) {
                    // MEM_LARGE_PAGES or non-lockable special region (already pinned) -> skip cleanly
                    skipped_lp_bytes += (seg_end - cur);
                    cur = seg_end;
                    continue;
                }
                last_err = err;
                stopped_quota = true;
                break;
            }
            cur += step;
            locked_bytes += step;
            if (r.prio >= 0 && r.prio < 6) locked_by_prio[r.prio] += step;
            since_mem_check += step;

            if (since_mem_check >= (128ULL * 1024ULL * 1024ULL)) {
                since_mem_check = 0;
                if (GlobalMemoryStatusEx(&ms)) {
                    size_t avail_now = (size_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
                    if (avail_now <= live_floor_mib) {
                        stopped_floor = true;
                        break;
                    }
                }
            }
        }
    }

    size_t avail_mib_end = avail_mib_start;
    if (GlobalMemoryStatusEx(&ms)) {
        avail_mib_end = (size_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
    }

    const size_t locked_routed = locked_by_prio[2] + locked_by_prio[3] + locked_by_prio[4] + locked_by_prio[5];
    LLAMA_LOG_INFO("win_mlock: locked %.1f MiB dense + %.1f MiB mtp_exps + %.1f MiB routed_exps (t0=%.1f, t1=%.1f, t2=%.1f, t3=%.1f) = %.1f / %zu MiB budget (skipped_lp=%.1f MiB, avail %zu -> %zu MiB%s%s)\n",
            locked_by_prio[0] / (1024.0 * 1024.0),
            locked_by_prio[1] / (1024.0 * 1024.0),
            locked_routed / (1024.0 * 1024.0),
            locked_by_prio[2] / (1024.0 * 1024.0),
            locked_by_prio[3] / (1024.0 * 1024.0),
            locked_by_prio[4] / (1024.0 * 1024.0),
            locked_by_prio[5] / (1024.0 * 1024.0),
            locked_bytes / (1024.0 * 1024.0),
            budget_mib,
            skipped_lp_bytes / (1024.0 * 1024.0),
            avail_mib_start,
            avail_mib_end,
            stopped_quota ? format(", stopped: quota err=%lu", (unsigned long)last_err).c_str() : "",
            stopped_floor ? ", stopped: OS safety floor" : "");
}

void llama_win_prewarm_hot(const std::vector<llama_win_mlock_range> & ranges, const char * env_spec) {
    if (!env_spec || env_spec[0] == '\0' || std::strcmp(env_spec, "0") == 0) {
        return;
    }

    typedef struct _WIN32_MEM_RANGE_ENTRY_LOCAL {
        PVOID  VirtualAddress;
        SIZE_T NumberOfBytes;
    } WIN32_MEM_RANGE_ENTRY_LOCAL;
    typedef BOOL (WINAPI *PFN_PrefetchVirtualMemory)(HANDLE, ULONG_PTR, WIN32_MEM_RANGE_ENTRY_LOCAL *, ULONG);

    HMODULE hK32 = GetModuleHandleA("kernel32.dll");
    auto pPrefetch = hK32 ? (PFN_PrefetchVirtualMemory)GetProcAddress(hK32, "PrefetchVirtualMemory") : nullptr;
    if (!pPrefetch) {
        return;
    }

    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return;
    }
    const size_t avail_mib_start = (size_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
    const size_t live_floor_mib = 1024;
    size_t budget_mib = 0;
    if (std::strcmp(env_spec, "auto") == 0 || std::strcmp(env_spec, "AUTO") == 0 || std::strcmp(env_spec, "1") == 0) {
        budget_mib = (avail_mib_start > live_floor_mib) ? (avail_mib_start - live_floor_mib) : 0;
    } else {
        long long parsed = std::atoll(env_spec);
        if (parsed <= 0) return;
        budget_mib = (size_t)parsed;
    }
    if (budget_mib < 64) return;
    const size_t budget_bytes = budget_mib * 1024ULL * 1024ULL;

    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    const uintptr_t page = (uintptr_t)si.dwPageSize;

    struct aligned_seg { uintptr_t p0, p1; int prio; };
    std::vector<aligned_seg> segs;
    segs.reserve(ranges.size());
    for (const auto & r : ranges) {
        if (!r.ptr || r.len == 0) continue;
        uintptr_t p0 = ((uintptr_t)r.ptr) & ~(page - 1);
        uintptr_t p1 = (((uintptr_t)r.ptr) + r.len + page - 1) & ~(page - 1);
        if (p1 > p0) segs.push_back({ p0, p1, r.prio });
    }
    std::sort(segs.begin(), segs.end(), [](const aligned_seg & a, const aligned_seg & b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        return a.p0 < b.p0;
    });
    std::vector<aligned_seg> merged;
    merged.reserve(segs.size());
    for (const auto & s : segs) {
        if (!merged.empty() && merged.back().prio == s.prio && s.p0 <= merged.back().p1) {
            if (s.p1 > merged.back().p1) merged.back().p1 = s.p1;
        } else {
            merged.push_back(s);
        }
    }

    // Issue batched PrefetchVirtualMemory per priority tier (dense -> mtp -> hot experts 0..63 -> 64..127 -> 128..175)
    std::vector<WIN32_MEM_RANGE_ENTRY_LOCAL> batch;
    batch.reserve(256);
    size_t warmed_bytes = 0;
    size_t warmed_by_prio[5] = { 0, 0, 0, 0, 0 };
    HANDLE hProc = GetCurrentProcess();

    auto flush_batch = [&]() {
        if (!batch.empty()) {
            pPrefetch(hProc, (ULONG_PTR)batch.size(), batch.data(), 0);
            batch.clear();
        }
    };

    for (const auto & r : merged) {
        if (warmed_bytes >= budget_bytes) break;
        size_t len = (size_t)(r.p1 - r.p0);
        size_t rem = budget_bytes - warmed_bytes;
        if (len > rem) len = (rem / page) * page;
        if (len == 0) break;
        batch.push_back({ (PVOID)r.p0, (SIZE_T)len });
        warmed_bytes += len;
        if (r.prio >= 0 && r.prio < 5) warmed_by_prio[r.prio] += len;
        if (batch.size() >= 128) flush_batch();
    }
    flush_batch();

    LLAMA_LOG_INFO("win_prewarm_hot: prefetched %.1f MiB dense + %.1f MiB mtp_exps + %.1f MiB hot_exps (t0=%.1f, t1=%.1f, t2=%.1f) = %.1f / %zu MiB\n",
            warmed_by_prio[0] / (1024.0 * 1024.0),
            warmed_by_prio[1] / (1024.0 * 1024.0),
            (warmed_by_prio[2] + warmed_by_prio[3] + warmed_by_prio[4]) / (1024.0 * 1024.0),
            warmed_by_prio[2] / (1024.0 * 1024.0),
            warmed_by_prio[3] / (1024.0 * 1024.0),
            warmed_by_prio[4] / (1024.0 * 1024.0),
            warmed_bytes / (1024.0 * 1024.0),
            budget_mib);
}
#endif
