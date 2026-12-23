# BLAStoise: Um projeto simples de BLAS
![alt text](img/BLAStoise.png)

## O que é um BLAS?

BLAS ou Basic Linear Algebra Subprograms são um apanhado de programas otimizados pra resolução de algebra linear,
então a ideia é lidar com vetores e matrizes de forma um pouco mais otimizada

## BLAStoise

Meu projeto de férias, um BLAS simples pra treino de estrutura de dados, algoritmos e algebra linear.
Provavelmente não sera tão otimizado quanto opções ja existentes mas pra apreender conceitos é bem util.

# CHECKLIST

![alt text](img/Evolutiva.png)

## 1. Level 1 (vetor-vetor)
 
- [x] `axpy`
  - [ ] SIMD explícito
  - [ ] Threads para vetores grandes
- [x] `scal`
  - [ ] Ignorar `inc <= 0`
  - [ ] SIMD explícito
- [x] `copy`
  - [ ] Stores não temporais para vetores grandes
- [x] `swap`
  - [ ] SIMD explícito
- [x] `dot`
  - [x] 4 acumuladores
  - [x] SIMD para `float` e `double`
  - [ ] Prefetch
  - [ ] Threads
- [ ] `dsdot` e `sdsdot`
- [x] `asum`
  - [x] 4 acumuladores
  - [x] SIMD
- [ ] `iamax`
  - [ ] SIMD com índices
- [ ] `nrm2`
  - [ ] Proteção contra overflow e underflow
  - [ ] SIMD
- [ ] `rotg`
- [ ] `rot`
  - [ ] SIMD
- [ ] `rotmg`
- [ ] `rotm`
  - [ ] SIMD
 
## 2. Level 2 (matriz-vetor)
 
Base: row-major e column-major, `lda`, transposição e triângulo superior ou inferior.
 
- [ ] `gemv`
  - [ ] Kernel SIMD com várias linhas ou colunas
  - [ ] Cache blocking
  - [ ] Threads
- [ ] `ger`
  - [ ] SIMD e desenrolamento
  - [ ] Threads
- [ ] `symv`
  - [ ] Ler cada elemento uma só vez
  - [ ] Blocking e SIMD
- [ ] `syr` e `syr2`
  - [ ] SIMD
- [ ] `trmv`
  - [ ] Blocos apoiados no `gemv`
- [ ] `trsv`
  - [ ] Blocos apoiados no `gemv`
- [ ] Banded: `gbmv`, `sbmv`, `tbmv`, `tbsv`
  - [ ] SIMD dentro da banda
- [ ] Packed: `spmv`, `spr`, `spr2`, `tpmv`, `tpsv`
  - [ ] SIMD por coluna
 
## 3. GEMM
 
- [ ] `gemm` ingênuo
- [ ] Ordem dos loops otimizada
- [ ] Microkernel SIMD (6×8 em `double`, 6×16 em `float`)
- [ ] Packing de A e B
- [ ] Cache blocking (MC, KC, NC)
- [ ] Tratamento das bordas
- [ ] Threads
 
## 4. Resto do Level 3
 
- [ ] `symm`
  - [ ] Reusar o kernel do `gemm` com packing simétrico
- [ ] `syrk`
  - [ ] Blocos sobre o `gemm`, só um triângulo
  - [ ] Threads com carga balanceada
- [ ] `syr2k`
  - [ ] Blocos sobre o `gemm`
- [ ] `trmm`
  - [ ] Kernel triangular e blocking
- [ ] `trsm`
  - [ ] Kernel triangular, atualizando o resto com `gemm`
  - [ ] Threads
 
## 5. Otimizações gerais
 
- [ ] Detecção da CPU em tempo de execução
- [ ] Kernels AVX-512
- [ ] Kernels NEON (ARM)
- [ ] Thread pool
- [ ] Ajuste automático dos blocos
 
## 6. Interface e acabamento
 
- [ ] Interface compatível com CBLAS
- [ ] README com gráficos de desempenho
 
## 7. Complexos
 
- [ ] Versões complexas das rotinas gerais, simétricas (onde existem) e triangulares
- [ ] Level 1: `dotu`, `dotc`, `csscal`/`zdscal`, `crotg`/`zrotg`, `csrot`/`zdrot`
- [ ] Level 2 hermitianas: `hemv`, `hbmv`, `hpmv`, `her`, `her2`, `hpr`, `hpr2`
- [ ] Level 2 gerais: `geru`, `gerc`
- [ ] Level 3 hermitianas: `hemm`, `herk`, `her2k`
- [ ] Kernels SIMD para complexos
