#pragma once


#include <torch/torch.h>

using namespace torch;

class FFN : public nn::Module {
public:
  virtual ~FFN() = default;
  virtual Tensor forward(Tensor x) = 0;
};

class FFN_SwiGLU : public FFN {
public:
  int d_model, d_hidden;

  FFN_SwiGLU(int d_model, int d_hidden, bool bias = true);

  torch::Tensor forward(Tensor x) override;

private:
  nn::Linear w1{nullptr};
  nn::Linear w2{nullptr};
  nn::Linear v{nullptr};
};

class FFN_ReLU : public FFN {
public:
  int d_model, d_hidden;

  FFN_ReLU(int d_model, int d_hidden, bool bias = true);

  torch::Tensor forward(Tensor x) override;

private:
  nn::Linear w1{nullptr};
  nn::Linear w2{nullptr};
};