#pragma once

#include <torch/torch.h>

class RMSNorm : public torch::nn::Module {
public:
  RMSNorm(int d_model, double eps = 1e-5);

  torch::Tensor forward(const torch::Tensor &x);

private:
int d_model;
  double eps;
  torch::Tensor gamma;
};