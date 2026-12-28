#pragma once

#include "dsdot.hpp"

namespace blastoise{

    inline float sdsdot(int n, float sb, const float* x, int incx,const float* y, int incy){
        return double(sb) + dsdot(n,x,incx,y,incy);
    }
}