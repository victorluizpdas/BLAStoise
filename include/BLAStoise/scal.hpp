#pragma once

namespace blastoise{
    
    template <typename T>
    void scal(int n,T alpha, T* x, int inc){

        if (n <= 0 || inc <= 0) return;

        for(int i = 0; i< n; i++){
            x[inc*i] *= alpha;
        }

    }
}