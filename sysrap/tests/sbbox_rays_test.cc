/**
~/o/sysrap/tests/sbbox_rays_test.sh
**/


#include "sbbox_rays.h"

int main()
{
    std::array<double,6> bboxd = { -100., -100., -100., 100., 100., 100. } ;
    std::array<float ,6> bboxf = { -100.f, -100.f, -100.f, 100.f, 100.f, 100.f } ;

    sbbox_rays* d = new sbbox_rays(  bboxd.data(), 1000, 2 );
    std::cout << d->desc() << "\n" ;

    sbbox_rays* f = new sbbox_rays(  bboxf.data(), 1000, 2 ) ;
    std::cout << f->desc() << "\n" ;

    NPFold* fold = f->serialize();



    return 0;
}
