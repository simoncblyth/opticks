#include <iostream>

#include "scuda.h"
#include "squad.h"
#include "sqat4.h"

#include "cuda_runtime.h"
#include "CUDA_CHECK.h"

#ifdef WITH_SLOG
#include "SLOG.hh"
#endif

#include "CSGSolid.h"
#include "CSGPrim.h"
#include "CSGNode.h"
#include "CSGParams.h"

#include "srpn.h"
#include "sparm.h"


#include "CU.h"

#ifdef WITH_SLOG
const plog::Severity CU::LEVEL = SLOG::EnvLevel("CU","DEBUG");
#endif




template <typename T>
T* CU::AllocArray(unsigned num_items ) // static
{
#ifdef WITH_SLOG
    LOG(LEVEL) << " num_items " << num_items  ;
#endif
    T* d_array = nullptr ;
    CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>( &d_array ), num_items*sizeof(T) ));
    return d_array ;
}



/**
CU::UploadArray
----------------

Allocate on device and copy from host to device

**/
template <typename T>
T* CU::UploadArray(const T* array, unsigned num_items ) // static
{
#ifdef WITH_SLOG
    LOG(LEVEL) << " num_items " << num_items  ;
#endif
    T* d_array = nullptr ;
    CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>( &d_array ), num_items*sizeof(T) ));
    CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>( d_array ), array, sizeof(T)*num_items, cudaMemcpyHostToDevice ));
    return d_array ;
}


/**
CU::UploadArray
----------------

Allocate on host and copy from device to host

**/

template <typename T>
T* CU::DownloadArray(const T* d_array, unsigned num_items ) // static
{
#ifdef WITH_SLOG
    LOG(LEVEL) << " num_items " << num_items  ;
#endif
    T* array = new T[num_items] ;
    CUDA_CHECK( cudaMemcpy( array, d_array, sizeof(T)*num_items, cudaMemcpyDeviceToHost ));
    return array ;
}


template CSG_API float* CU::UploadArray<float>(const float* array, unsigned num_items) ;
template CSG_API float* CU::DownloadArray<float>(const float* d_array, unsigned num_items) ;

template CSG_API unsigned* CU::UploadArray<unsigned>(const unsigned* array, unsigned num_items) ;
template CSG_API unsigned* CU::DownloadArray<unsigned>(const unsigned* d_array, unsigned num_items) ;

template CSG_API float4* CU::UploadArray<float4>(const float4* array, unsigned num_items) ;
template CSG_API float4* CU::DownloadArray<float4>(const float4* d_array, unsigned num_items) ;

template CSG_API CSGParams* CU::UploadArray<CSGParams>(const CSGParams* d_array, unsigned num_items) ;

template CSG_API CSGNode* CU::UploadArray<CSGNode>(const CSGNode* d_array, unsigned num_items) ;
template CSG_API CSGNode* CU::DownloadArray<CSGNode>(const CSGNode* d_array, unsigned num_items) ;

template CSG_API quad4* CU::AllocArray<quad4>(unsigned num_items) ;
template CSG_API quad4* CU::UploadArray<quad4>(const quad4* d_array, unsigned num_items) ;
template CSG_API quad4* CU::DownloadArray<quad4>(const quad4* d_array, unsigned num_items) ;

template CSG_API qat4* CU::UploadArray<qat4>(const qat4* d_array, unsigned num_items) ;
template CSG_API qat4* CU::DownloadArray<qat4>(const qat4* d_array, unsigned num_items) ;

template CSG_API CSGPrim* CU::UploadArray<CSGPrim>(const CSGPrim* d_array, unsigned num_items) ;
template CSG_API CSGPrim* CU::DownloadArray<CSGPrim>(const CSGPrim* d_array, unsigned num_items) ;

template CSG_API CSGSolid* CU::UploadArray<CSGSolid>(const CSGSolid* d_array, unsigned num_items) ;
template CSG_API CSGSolid* CU::DownloadArray<CSGSolid>(const CSGSolid* d_array, unsigned num_items) ;

template CSG_API srpn* CU::UploadArray<srpn>(const srpn* d_array, unsigned num_items) ;
template CSG_API srpn* CU::DownloadArray<srpn>(const srpn* d_array, unsigned num_items) ;

template CSG_API sparm* CU::UploadArray<sparm>(const sparm* d_array, unsigned num_items) ;
template CSG_API sparm* CU::DownloadArray<sparm>(const sparm* d_array, unsigned num_items) ;





template <typename T>
T* CU::UploadVec(const std::vector<T>& vec)
{
    unsigned num_items = vec.size() ;
    unsigned num_bytes = num_items*sizeof(T) ;
#ifdef WITH_SLOG
    LOG(LEVEL) << " num_items " << num_items  ;
#endif
    T* d_array = nullptr ;
    CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>( &d_array ), num_bytes ));
    CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>( d_array ), vec.data(), num_bytes, cudaMemcpyHostToDevice ));
    return d_array ;
}

template CSG_API CSGPrim* CU::UploadVec<CSGPrim>(const std::vector<CSGPrim>& vec ) ;
template CSG_API float*     CU::UploadVec<float>(const std::vector<float>& vec ) ;
template CSG_API unsigned*  CU::UploadVec<unsigned>(const std::vector<unsigned>& vec ) ;


template <typename T>
void CU::DownloadVec(std::vector<T>& vec, const T* d_array, unsigned num_items)  // static
{
#ifdef WITH_SLOG
    LOG(LEVEL) << " num_items " << num_items ;
#endif
    unsigned num_bytes = num_items*sizeof(T) ;
    vec.clear();
    vec.resize(num_items);
    CUDA_CHECK( cudaMemcpy( vec.data(), d_array, num_bytes, cudaMemcpyDeviceToHost ));
}

template CSG_API void CU::DownloadVec<CSGPrim>(std::vector<CSGPrim>& vec,  const CSGPrim* d_array, unsigned num_items) ;
template CSG_API void CU::DownloadVec<float>(std::vector<float>& vec,  const float* d_array, unsigned num_items) ;
template CSG_API void CU::DownloadVec<unsigned>(std::vector<unsigned>& vec,  const unsigned* d_array, unsigned num_items) ;




void CU::ConfigureLaunch1D( dim3& numBlocks, dim3& threadsPerBlock, unsigned num, unsigned threads_per_block ) // static
{
    threadsPerBlock.x = threads_per_block ;
    threadsPerBlock.y = 1 ;
    threadsPerBlock.z = 1 ;

    numBlocks.x = (num + threadsPerBlock.x - 1) / threadsPerBlock.x ;
    numBlocks.y = 1 ;
    numBlocks.z = 1 ;
}



