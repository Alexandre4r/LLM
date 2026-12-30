#include "../include/RMSNorm.hpp"
#include <stdexcept>

RMSNorm::RMSNorm(int d_model, double eps) : d_model(d_model), eps(eps) {
  gamma = register_parameter("gamma", torch::ones(d_model));

}

torch::Tensor RMSNorm::forward(const torch::Tensor &x){
  if(x.size(-1) != d_model){
    throw std::runtime_error("RMSNorm: Forward impossible, tensor doesnt match the model_dimension");
  }
  torch::Tensor sqr_mod = torch::sum(torch::pow(x, 2), -1, true);
  return x * gamma / torch::sqrt(sqr_mod/x.size(-1) + eps);
}