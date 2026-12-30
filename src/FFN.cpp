#include "../include/FFN.hpp"

using namespace torch;

FFN_SwiGLU::FFN_SwiGLU(int d_model, int d_hidden, bool bias, torch::Dtype type)
    : d_model(d_model), d_hidden(d_hidden) {
  w1 = register_module(
      "w1", nn::Linear(nn::LinearOptions(d_model, d_hidden).bias(bias)));
  w2 = register_module(
      "w2", nn::Linear(nn::LinearOptions(d_hidden, d_model).bias(bias)));
  v = register_module(
      "v", nn::Linear(nn::LinearOptions(d_model, d_hidden).bias(bias)));

  w1->to(type);
  w2->to(type);
  v->to(type);
}

Tensor FFN_SwiGLU::forward(const Tensor &x) {
  Tensor output = w2(silu(w1(x)) * v(x));
  return output;
}

FFN_ReLU::FFN_ReLU(int d_model, int d_hidden, bool bias, torch::Dtype type)
    : d_model(d_model), d_hidden(d_hidden) {
  w1 = register_module(
      "w1", nn::Linear(nn::LinearOptions(d_model, d_hidden).bias(bias)));
  w2 = register_module(
      "w2", nn::Linear(nn::LinearOptions(d_hidden, d_model).bias(bias)));

  w1->to(type);
  w2->to(type);
}

Tensor FFN_ReLU::forward(const Tensor &x) {
  Tensor output = w2(relu(w1(x)));
  return output;
}