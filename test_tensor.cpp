#include "tensor.hpp"
#include "ops.hpp"
#include <cassert>
#include <iostream>

int main(){
    Tensor<int> tensor({2, 3});

    // Test setting and getting values
    tensor.at({0, 0}) = 1;
    tensor.at({0, 1}) = 2;
    tensor.at({0, 2}) = 3;
    tensor.at({1, 0}) = 4;
    tensor.at({1, 1}) = 5;
    tensor.at({1, 2}) = 6;

    assert(tensor.getShape() == std::vector<size_t>({2, 3}));
    assert(tensor.getStrides() == std::vector<size_t>({3, 1}));
    assert(tensor.getData() == std::vector<int>({1, 2, 3, 4, 5, 6}));
    assert(tensor.at({0, 0}) == 1);
    assert(tensor.at({0, 1}) == 2);
    assert(tensor.at({0, 2}) == 3);
    assert(tensor.at({1, 0}) == 4);
    assert(tensor.at({1, 1}) == 5);
    assert(tensor.at({1, 2}) == 6);

    // Print the tensor
    std::cout << "Tensor contents:" << std::endl;
    tensor.print2D();

    Tensor<float> t({2, 3});
    bool threw = false;
    try {
        tensor.at({1, 2, 5}); // should throw
    } catch (const std::out_of_range&) {
        threw = true;
    }
    assert(threw);

    // Test transpose
    Tensor<int> transposed = transpose(tensor);
    assert(transposed.getShape() == std::vector<size_t>({3, 2}));
    assert(transposed.at({0, 0}) == 1);
    assert(transposed.at({0, 1}) == 4);
    assert(transposed.at({1, 0}) == 2);
    assert(transposed.at({1, 1}) == 5);

    // Test matrix multiplication
    Tensor<int> A({2, 3});
    A.at({0, 0}) = 1; A.at({0, 1}) = 2; A.at({0, 2}) = 3;
    A.at({1, 0}) = 4; A.at({1, 1}) = 5; A.at({1, 2}) = 6;

    Tensor<int> B({3, 2});
    B.at({0, 0}) = 7; B.at({0, 1}) = 8;
    B.at({1, 0}) = 9; B.at({1, 1}) = 10;
    B.at({2, 0}) = 11; B.at({2, 1}) = 12;

    Tensor<int> C = matmul(A, B);
    assert(C.getShape() == std::vector<size_t>({2, 2}));
    assert(C.at({0, 0}) == 58); // 1*7 + 2*9 + 3*11
    assert(C.at({0, 1}) == 64); // 1*8 + 2*10 + 3*12
    assert(C.at({1, 0}) == 139); // 4*7 + 5*9 + 6*11
    assert(C.at({1, 1}) == 154); // 4*8 + 5*10 + 6*12   

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
