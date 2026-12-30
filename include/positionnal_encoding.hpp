#pragma once

#include <ATen/core/TensorBody.h>
#include <torch/torch.h>

class Positionnal_Encoding : public torch::nn::Module {
public:
  virtual ~Positionnal_Encoding() = default;
  virtual torch::Tensor forward(const torch::Tensor &x) = 0;
};

class RoPE : public Positionnal_Encoding {
public:
  RoPE(int d_model, int s, int base = 10000);

  torch::Tensor forward(const torch::Tensor &x) override;

private:
  int d_model;
  torch::Tensor cos_matrix;
  torch::Tensor sin_matrix;
};