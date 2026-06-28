#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <algorithm>
#include <iostream>
#include <stdexcept>
template <typename T>
class Tensor {
    std::vector<T> data;
    std::vector<size_t> shape;
    std::vector<size_t> strides;

    public:
        Tensor(const std::vector<size_t>& shape): shape(shape){
            size_t value = 1;

            for (size_t i = shape.size(); i > 0; --i) {
                strides.push_back(value);
                value *= shape[i - 1];
            }
            reverse(strides.begin(), strides.end());
            data.resize(value, 0);
        }

        T& at(const std::vector<size_t>& indices) {
            if(indices.size() != shape.size()) {
                throw std::out_of_range("Number of indices does not match tensor dimensions.");
            }
            size_t index = 0;
            for (size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] >= shape[i]) {
                    throw std::out_of_range("Index is out of bounds.");
                }
                index += indices[i] * strides[i];
            }
            return data[index];
        }
        const T& at(const std::vector<size_t>& indices)  
        const{
            if(indices.size() != shape.size()) {
                throw std::out_of_range("Number of indices does not match tensor dimensions.");
            }
            size_t index = 0;
            for (size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] >= shape[i]) {
                    throw std::out_of_range("Index is out of bounds.");
                }
                index += indices[i] * strides[i];
            }
            return data[index];
        }
        void print1D(){
            bool notFirst = false;
            std::cout << "[";
            for (const auto& val : data) {
                if (notFirst) {
                    std::cout << ", ";
                }
                std::cout << val;
                notFirst = true;
            }
            std::cout << "]"<< std::endl;
        }

        void print2D() {
            std::cout << "[ " << std::endl;
            for (size_t i = 0; i < shape[0]; ++i) {
                std::cout << "[";
                for (size_t j = 0; j < shape[1]; ++j) {
                    std::cout << at({i, j});
                    if (j < shape[1] - 1) {
                        std::cout << ", ";
                    }
                }
                std::cout << "]" << std::endl;
            }
            std::cout << "]" << std::endl;
        }

        const std::vector<size_t>& getShape() const {
            return shape;
        }

        const std::vector<size_t>& getStrides() const {
            return strides;
        }

        const std::vector<T>& getData() const {
            return data;
        }
};

#endif