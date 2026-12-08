#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdlib.h>
#include <unistd.h>

#ifndef __APPLE__
#include <dlfcn.h>
#endif

static long capped_pages(int name)
{
    if (name != _SC_PHYS_PAGES)
        return 0;
    const char *pages = getenv("VOLAS_TEST_HOST_PAGES");
    if (pages == NULL || *pages == '\0')
        return 0;
    char *end;
    long count = strtol(pages, &end, 10);
    return *end == '\0' && count > 0 ? count : 0;
}

#ifdef __APPLE__
static long host_cap_sysconf(int name)
{
    long count = capped_pages(name);
    return count != 0 ? count : sysconf(name);
}

__attribute__((used, section("__DATA,__interpose")))
static const struct {
    long (*replacement)(int);
    long (*original)(int);
} host_cap_interpose = {host_cap_sysconf, sysconf};
#else
long sysconf(int name)
{
    long count = capped_pages(name);
    if (count != 0)
        return count;
    long (*original)(int) = (long (*)(int))dlsym(RTLD_NEXT, "sysconf");
    return original(name);
}
#endif
