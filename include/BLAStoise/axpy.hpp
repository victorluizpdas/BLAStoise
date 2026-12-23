#pragma once

namespace blastoise{

    template <typename T>
    void axpy(int n, T alpha, const T* x, int incx, T* y, int incy){

        int indx = (incx > 0)? 0: (n-1)*(-incx);
        int indy = (incy > 0)? 0: (n-1)*(-incy);

        for(int i = 0; i < n; i++){

            y[indy + i*incy] += x[indx + i*incx] * alpha;
        }

    }
}