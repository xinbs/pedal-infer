// Opt-in, process-local large pages for the CPU expert copies on Windows.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstddef>

namespace pedal {
void* large_copy(size_t bytes, size_t* allocated, size_t* budget) {
    const size_t page = GetLargePageMinimum();
    if (!page || bytes > *budget) return nullptr;
    const size_t rounded = ((bytes + page - 1) / page) * page;
    MEMORYSTATUSEX memory{sizeof(MEMORYSTATUSEX)};
    if (rounded > *budget || !GlobalMemoryStatusEx(&memory)
        || memory.ullAvailPhys < rounded + (10ULL << 30)) return nullptr;

    // Restore the original token state immediately after VirtualAlloc.
    // The OS releases these mappings through the engine's usual VirtualFree.
    TOKEN_PRIVILEGES request{}, saved{};
    request.PrivilegeCount = 1;
    request.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    if (!LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &request.Privileges[0].Luid))
        return nullptr;
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token))
        return nullptr;
    DWORD length = 0;
    void* p = nullptr;
    if (AdjustTokenPrivileges(token, FALSE, &request, sizeof(saved), &saved, &length)
        && GetLastError() == ERROR_SUCCESS) {
        p = VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (saved.PrivilegeCount)
            AdjustTokenPrivileges(token, FALSE, &saved, 0, nullptr, nullptr);
    }
    CloseHandle(token);
    if (p) {
        *budget -= rounded;
        *allocated = rounded;
    }
    return p;
}
}  // namespace pedal
