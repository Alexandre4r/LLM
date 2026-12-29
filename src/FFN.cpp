#include "../include/FFN.hpp"
#include <ATen/core/op_registration/op_registration.h>
#include <torch/nn/options/linear.h>

using namespace torch;

FFN_SwiGLU::FFN_SwiGLU(int d_model, int d_hidden, bool bias)
    : d_model(d_model), d_hidden(d_hidden) {
  w1 = register_module(
      "w1", nn::Linear(nn::LinearOptions(d_model, d_hidden).bias(bias)));
  w2 = register_module(
      "w2", nn::Linear(nn::LinearOptions(d_hidden, d_model).bias(bias)));
  v = register_module(
      "v", nn::Linear(nn::LinearOptions(d_model, d_hidden).bias(bias)));
}

Tensor FFN_SwiGLU::forward(Tensor x) {
  Tensor output = w2(silu(w1(x)) * v(x));
  return output;
}

FFN_ReLU::FFN_ReLU(int d_model, int d_hidden, bool bias)
    : d_model(d_model), d_hidden(d_hidden) {
  w1 = register_module(
      "w1", nn::Linear(nn::LinearOptions(d_model, d_hidden).bias(bias)));
  w2 = register_module(
      "w2", nn::Linear(nn::LinearOptions(d_hidden, d_model).bias(bias)));
}

Tensor FFN_ReLU::forward(Tensor x) {
  Tensor output = w2(relu(w1(x)));
  return output;
}