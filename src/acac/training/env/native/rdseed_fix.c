/*
 * std::random_device::_M_getval() を getrandom(2) で置き換える。
 * AMD Zen 5 の RDSEED の不具合(README.md)を避けるため、ワーカーに LD_PRELOAD で読み込ませる。
 */
#include <sys/random.h>

unsigned int _ZNSt13random_device9_M_getvalEv(void *self) {
    (void)self;
    unsigned int value;
    while (getrandom(&value, sizeof value, 0) != (ssize_t)sizeof value) {
    }
    return value;
}
