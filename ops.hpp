#ifndef OPS_HPP
#define OPS_HPP

#include <vector>
#include "tensor.hpp"
#include <stdexcept>

template <typename T>
Tensor<T> transpose(const Tensor<T>& tensor){
    const std::vector<size_t>& shape = tensor.getShape();
    if (shape.size() != 2) {
        throw std::invalid_argument("Transpose is only supported for 2D tensors.");
    }

    Tensor<T> result({shape[1], shape[0]});
    for (size_t i = 0; i < shape[0]; ++i) {
        for (size_t j = 0; j < shape[1]; ++j) {
            result.at({j, i}) = tensor.at({i, j});
        }
    }
    return result;
}

template <typename T>
Tensor<T> matmul(const Tensor<T>& A, const Tensor<T>& B){
    const std::vector<size_t>& shapeA = A.getShape();
    const std::vector<size_t>& shapeB = B.getShape();

    if (shapeA.size() != 2 || shapeB.size() != 2) {
        throw std::invalid_argument("Both tensors must be 2D for matrix multiplication.");
    }

    if (shapeA[1] != shapeB[0]) {
        throw std::invalid_argument("Inner dimensions must match for matrix multiplication.");
    }

    Tensor<T> result({shapeA[0], shapeB[1]});
    for(size_t i = 0; i < shapeA[0]; i++){
        for(size_t j = 0; j < shapeB[1]; j++){
            T sum = 0;
            for(size_t k = 0; k < shapeA[1]; k++){
                sum += A.at({i, k}) * B.at({k, j});
            }
            result.at({i, j}) = sum;
        }
    }
    return result;
}
#endif // OPS_HPP