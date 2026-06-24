# mlcore

A machine learning library built from scratch in modern C++ (C++20).

## Motivation

Built as a learning project to understand the internals of ML frameworks like PyTorch and TensorFlow — from tensor storage to automatic differentiation.

## Milestones

- [x] Milestone 1: Tensor class with stride-based indexing
- [ ] Milestone 2: Linear algebra operations
- [ ] Milestone 3: Computational graph
- [ ] Milestone 4: Automatic differentiation
- [ ] Milestone 5: Neural network layers
- [ ] Milestone 6: Loss functions
- [ ] Milestone 7: Optimizers (SGD, Adam)
- [ ] Milestone 8: Dataset loaders
- [ ] Milestone 9: Training loop
- [ ] Milestone 10: Model serialization

## Building

```bash
clang++ -std=c++20 -o main main.cpp
clang++ -std=c++20 -o test test_tensor.cpp
```

## Current Features

### Tensor
- N-dimensional tensor with contiguous memory storage
- Stride-based indexing
- Bounds checked element access via `at()`

```cpp
Tensor<float> t({2, 3});   // 2x3 matrix
t.at({0, 1}) = 5.0;        // set element
float x = t.at({0, 1});    // get element
```
