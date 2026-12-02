
#include "sbbox_rays.h"

int main()
{
    std::array<double,6> bbox = { -100., -100., -100., 100., 100., 100. } ;

    sbbox_rays bbr ;
    bbr.add_fibonacci_lattice( bbox, 1000 );

    std::cout << bbr.rays.size() << "\n" ;

    return 0;
}
