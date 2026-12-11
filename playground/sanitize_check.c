#include <stdio.h>

int main(void) {
#ifdef __SANITIZE_ADDRESS__
    printf("ASan is enabled.\n");
#else
    printf("ASan is NOT enabled.\n");
#endif
    return 0;
}
