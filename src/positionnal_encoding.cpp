#include "../include/positionnal_encoding.hpp"
#include <stdexcept>

RoPE::RoPE(int d_model, int s, int base) : d_model(d_model) {
  if (d_model % 2 != 0) {
    throw std::runtime_error("Model dimension must be pair to use RoPE");
  }
  torch::Tensor exponent = -2.0 *
                           torch::arange(0, d_model / 2, torch::kFloat) /
                           d_model;                // [d_model/2]
  torch::Tensor freq = torch::pow(base, exponent); //[d_model/2]
  torch::Tensor pos =
      torch::arange(0, s, 1, torch::kFloat); //[s,1]
  torch::Tensor angle = torch::outer(pos, freq);          //[s, d_model/2]
  cos_matrix = torch::cos(angle);                         //[s, d_model/2]
  sin_matrix = torch::sin(angle);                         //[s, d_model/2]
}

torch::Tensor RoPE::forward(const torch::Tensor &x) {
  if(x.size(-1) != d_model){
    throw std::runtime_error("RoPE : Forward impossible, tensor doesnt match the model_dimension");
  }
  torch::Tensor x_even = x.slice(-1, 0, d_model, 2); // [b, h, s, d_model]
  torch::Tensor x_odd = x.slice(-1, 1, d_model, 2);
  int n = x.size(-2);
  if(n> cos_matrix.size(0)){
    throw std::runtime_error("Error : Block_size greater than the RoPE matrix dimension");
  }
  torch::Tensor cos_n = cos_matrix.slice(-2, 0, n);
  torch::Tensor sin_n = sin_matrix.slice(-2, 0, n);
  torch::Tensor output =
      torch::stack(
          {x_even * cos_n - x_odd * sin_n, x_even * sin_n + x_odd * cos_n}, -1)
          .flatten(-2);
  return output;
}