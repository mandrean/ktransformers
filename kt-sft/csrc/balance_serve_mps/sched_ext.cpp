#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch/serialize.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace scheduler {

using Token = uint32_t;
using QueryID = uint64_t;
using TokenLength = size_t;
using PrefillTask = std::tuple<QueryID, TokenLength, TokenLength>;

namespace {

int64_t device_count_for_backend(const std::string &backend) {
  if (backend == "cpu") {
    return 1;
  }
  if (backend == "mps") {
    return torch::mps::is_available() ? 1 : 0;
  }
  return 0;
}

std::string device_string_for_backend(const std::string &backend, size_t index) {
  if (backend == "mps") {
    return "mps";
  }
  if (backend == "cpu") {
    return "cpu";
  }
  throw std::runtime_error("Unsupported accelerator backend for Apple sched_ext: " + backend);
}

torch::Device torch_device_for_string(const std::string &device_str) {
  return torch::Device(device_str);
}

std::vector<int64_t> tensor_shape(std::initializer_list<int64_t> dims) {
  return std::vector<int64_t>(dims);
}

py::bytes pickle_dumps(const py::object &obj) {
  return py::module_::import("pickle").attr("dumps")(obj).cast<py::bytes>();
}

template <typename T>
T pickle_loads(const py::bytes &payload) {
  return py::module_::import("pickle").attr("loads")(payload).cast<T>();
}

} // namespace

struct ModelSettings {
  std::string model_path;
  size_t params_count = 0;
  size_t layer_count = 0;
  size_t num_k_heads = 0;
  size_t k_head_dim = 0;
  double bytes_per_params = 0.0;
  double bytes_per_kv_cache_element = 0.0;

  size_t params_size() const {
    return static_cast<size_t>(params_count * bytes_per_params);
  }

  size_t bytes_per_token_kv_cache() const {
    return static_cast<size_t>(
        bytes_per_kv_cache_element * num_k_heads * k_head_dim);
  }
};

struct SampleOptions {
  double temperature = 1.0;
  double top_p = 1.0;
};

struct Settings {
  std::string model_name;
  std::string quant_type;
  ModelSettings model_settings;
  size_t page_size = 256;
  std::vector<size_t> gpu_device_id = {0};
  size_t gpu_memory_size = 0;
  double memory_utilization_percentage = 1.0;
  size_t max_batch_size = 1;
  size_t recommended_chunk_prefill_token_count = 1;
  SampleOptions sample_options;
  size_t sched_metrics_port = 0;
  bool gpu_only = false;
  bool use_self_defined_head_dim = false;
  size_t self_defined_head_dim = 0;
  bool full_kv_cache_on_each_gpu = false;
  bool k_cache_on = true;
  bool v_cache_on = true;
  std::string kvc2_config_path;
  std::string kvc2_root_path;
  double memory_pool_size_GB = 0.0;
  size_t evict_count = 0;
  std::string strategy_name;
  size_t kvc2_metrics_port = 0;
  bool load_from_disk = false;
  bool save_to_disk = false;
  std::string accelerator_backend = "mps";

  size_t gpu_device_count = 0;
  std::optional<size_t> total_kvcache_pages;
  std::vector<std::string> devices;

  void auto_derive() {
    std::string backend = accelerator_backend.empty() ? "mps" : accelerator_backend;
    gpu_device_count = gpu_device_id.empty() ? 1 : gpu_device_id.size();
    if (backend == "mps" || backend == "cpu") {
      gpu_device_id = {0};
      gpu_device_count = 1;
    }

    const int64_t available = device_count_for_backend(backend);
    if (available < static_cast<int64_t>(gpu_device_count)) {
      throw std::runtime_error(
          "Not enough " + backend + " devices available: need " +
          std::to_string(gpu_device_count) + ", have " + std::to_string(available));
    }

    devices.clear();
    for (size_t idx = 0; idx < gpu_device_count; ++idx) {
      devices.push_back(device_string_for_backend(backend, idx));
    }

    size_t head_per_device = model_settings.num_k_heads;
    if (!full_kv_cache_on_each_gpu && gpu_device_count > 0) {
      if (model_settings.num_k_heads % gpu_device_count != 0) {
        throw std::runtime_error(
            "num_k_heads " + std::to_string(model_settings.num_k_heads) +
            " is not divisible by gpu_device_count " + std::to_string(gpu_device_count));
      }
      head_per_device = model_settings.num_k_heads / gpu_device_count;
    }

    const size_t gpu_memory_available = static_cast<size_t>(
        static_cast<double>(gpu_memory_size) * memory_utilization_percentage);
    size_t kv_cache_on_count =
        static_cast<size_t>(k_cache_on) + static_cast<size_t>(v_cache_on);
    if (kv_cache_on_count == 0) {
      kv_cache_on_count = 1;
    }

    const size_t head_dim =
        use_self_defined_head_dim ? self_defined_head_dim : model_settings.k_head_dim;
    const double bytes_per_page = static_cast<double>(kv_cache_on_count) *
                                  static_cast<double>(head_per_device) *
                                  static_cast<double>(head_dim) *
                                  model_settings.bytes_per_kv_cache_element *
                                  static_cast<double>(page_size) *
                                  static_cast<double>(model_settings.layer_count);
    if (bytes_per_page <= 0.0) {
      throw std::runtime_error(
          "Unable to derive total_kvcache_pages from zero-sized model settings");
    }

    const size_t max_pages =
        std::max<size_t>(1, static_cast<size_t>(gpu_memory_available / bytes_per_page));
    if (!total_kvcache_pages.has_value()) {
      total_kvcache_pages = max_pages;
    } else if (total_kvcache_pages.value() > max_pages) {
      throw std::runtime_error(
          "total_kvcache_pages " + std::to_string(total_kvcache_pages.value()) +
          " exceeds max supported " + std::to_string(max_pages));
    }
  }
};

struct BatchQueryTodo {
  std::vector<QueryID> query_ids;
  std::vector<torch::Tensor> query_tokens;
  std::vector<TokenLength> query_lengths;
  std::vector<torch::Tensor> block_indexes;
  std::optional<torch::Tensor> attn_masks;
  std::optional<torch::Tensor> rope_ranges;
  std::vector<SampleOptions> sample_options;
  std::vector<PrefillTask> prefill_mini_batches;
  std::vector<std::vector<QueryID>> decode_mini_batches;
  std::vector<std::vector<std::vector<int>>> stop_criteria;

  std::string debug() const {
    return "BatchQueryTodo(query_ids=" + std::to_string(query_ids.size()) + ")";
  }

  bool empty() const {
    return prefill_mini_batches.empty() && decode_mini_batches.empty();
  }
};

struct QueryUpdate {
  QueryID id = 0;
  bool ok = true;
  bool is_prefill = true;
  bool decode_done = false;
  TokenLength active_position = 0;
  Token generated_token = 0;

  std::string debug() const {
    return "QueryUpdate(id=" + std::to_string(id) + ", active_position=" +
           std::to_string(active_position) + ")";
  }
};

struct InferenceContext {
  std::vector<torch::Tensor> k_cache;
  std::vector<torch::Tensor> v_cache;
};

struct QueryAdd {
  std::vector<Token> query_token;
  TokenLength query_length = 0;
  TokenLength estimated_length = 0;
  std::vector<std::vector<int>> stop_criteria;
  SampleOptions sample_options;
  int64_t user_id = -1;
  int SLO_TTFT_ms = static_cast<int>(1e9);
  int SLO_TBT_ms = static_cast<int>(1e9);
};

struct ActiveQuery {
  QueryID id = 0;
  torch::Tensor query_tensor;
  int query_length = 0;
  int estimated_length = 0;
  torch::Tensor block_index;
  SampleOptions sample_options;
  std::vector<std::vector<int>> stop_criteria;
  int active_position = 0;
  std::string status = "prefill";
  int arrival_order = 0;
};

class Scheduler {
public:
  void init(const Settings &settings) {
    std::scoped_lock lock(mutex_);
    stop_requested_ = false;
    settings_ = settings;
    settings_.auto_derive();
    free_blocks_.clear();
    const size_t total_pages = settings_.total_kvcache_pages.value_or(1);
    for (size_t idx = 0; idx < total_pages; ++idx) {
      free_blocks_.push_back(static_cast<int>(idx));
    }
    queries_.clear();
    next_query_id_ = 1;
    arrival_order_ = 0;
    context_ = create_inference_context();
    if (settings_.load_from_disk) {
      load_caches();
    }
  }

  void run() {
    while (true) {
      {
        std::scoped_lock lock(mutex_);
        if (stop_requested_) {
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }

  void stop() {
    std::scoped_lock lock(mutex_);
    if (settings_.save_to_disk) {
      save_caches();
    }
    stop_requested_ = true;
  }

  QueryID add_query(const QueryAdd &query) {
    std::scoped_lock lock(mutex_);
    const QueryID query_id = next_query_id_++;
    ++arrival_order_;

    const int estimated_length =
        std::max<int>({static_cast<int>(query.estimated_length),
                       static_cast<int>(query.query_length), 1});
    auto query_tensor =
        torch::zeros({estimated_length}, torch::dtype(torch::kInt32));
    if (!query.query_token.empty()) {
      std::vector<int32_t> prompt_tokens;
      prompt_tokens.reserve(query.query_token.size());
      for (const auto token : query.query_token) {
        prompt_tokens.push_back(static_cast<int32_t>(token));
      }
      auto prompt_tensor = torch::tensor(prompt_tokens, torch::dtype(torch::kInt32));
      query_tensor.narrow(0, 0, static_cast<int64_t>(query.query_token.size()))
          .copy_(prompt_tensor);
    }

    const int block_count = std::max<int>(
        1, (estimated_length + static_cast<int>(settings_.page_size) - 1) /
               static_cast<int>(settings_.page_size));
    if (free_blocks_.size() < static_cast<size_t>(block_count)) {
      throw std::runtime_error(
          "Not enough KV-cache blocks available for query " +
          std::to_string(query_id));
    }

    std::vector<int32_t> block_values;
    block_values.reserve(block_count);
    for (int idx = 0; idx < block_count; ++idx) {
      block_values.push_back(free_blocks_.front());
      free_blocks_.erase(free_blocks_.begin());
    }
    auto block_index = torch::tensor(block_values, torch::dtype(torch::kInt32));
    std::string status = query.query_length == 0 ? "decode" : "prefill";

    ActiveQuery active_query;
    active_query.id = query_id;
    active_query.query_tensor = std::move(query_tensor);
    active_query.query_length = static_cast<int>(query.query_length);
    active_query.estimated_length = estimated_length;
    active_query.block_index = std::move(block_index);
    active_query.sample_options = query.sample_options;
    active_query.stop_criteria = query.stop_criteria;
    active_query.status = std::move(status);
    active_query.arrival_order = arrival_order_;
    queries_.push_back(std::move(active_query));
    return query_id;
  }

  void cancel_query(QueryID query_id) {
    std::scoped_lock lock(mutex_);
    auto it = find_query(query_id);
    if (it == queries_.end()) {
      return;
    }
    release_blocks(it->block_index);
    queries_.erase(it);
  }

  void cancel(QueryID query_id) { cancel_query(query_id); }

  BatchQueryTodo update_last_batch(const std::vector<QueryUpdate> &updates) {
    std::scoped_lock lock(mutex_);
    for (const auto &update : updates) {
      auto it = find_query(update.id);
      if (it == queries_.end()) {
        continue;
      }
      it->active_position = static_cast<int>(update.active_position);
      if (it->active_position >= 0 && it->active_position < it->estimated_length) {
        it->query_tensor.index_put_(
            {it->active_position}, static_cast<int64_t>(update.generated_token));
      }

      if (update.decode_done || it->active_position >= it->estimated_length - 1) {
        release_blocks(it->block_index);
        it = queries_.erase(it);
        if (it == queries_.end()) {
          continue;
        }
      } else if (update.is_prefill && it->active_position < it->query_length) {
        it->status = "prefill";
      } else {
        it->status = "decode";
      }
    }
    return build_batch();
  }

  InferenceContext get_inference_context() const {
    std::scoped_lock lock(mutex_);
    return context_;
  }

private:
  InferenceContext create_inference_context() const {
    InferenceContext context;
    const std::string backend =
        settings_.accelerator_backend.empty() ? "mps" : settings_.accelerator_backend;
    const auto dtype = backend == "mps" ? torch::kFloat16 : torch::kBFloat16;
    const int64_t page_count =
        static_cast<int64_t>(settings_.total_kvcache_pages.value_or(1));
    const int64_t layer_count =
        static_cast<int64_t>(settings_.model_settings.layer_count);
    const int64_t num_heads =
        static_cast<int64_t>(settings_.model_settings.num_k_heads);
    const int64_t head_dim = static_cast<int64_t>(
        settings_.use_self_defined_head_dim ? settings_.self_defined_head_dim
                                            : settings_.model_settings.k_head_dim);
    const int64_t page_size = static_cast<int64_t>(settings_.page_size);
    const size_t device_count = std::max<size_t>(settings_.gpu_device_count, 1);

    for (size_t device_idx = 0; device_idx < device_count; ++device_idx) {
      const std::string device_name =
          device_string_for_backend(backend, device_idx);
      auto options =
          torch::TensorOptions().dtype(dtype).device(torch_device_for_string(device_name));
      if (settings_.k_cache_on) {
        context.k_cache.push_back(torch::zeros(
            {layer_count, page_count, page_size, num_heads, head_dim}, options));
      }
      if (settings_.v_cache_on) {
        context.v_cache.push_back(torch::zeros(
            {layer_count, page_count, page_size, num_heads, head_dim}, options));
      }
    }
    return context;
  }

  std::string cache_file(const std::string &cache_name, size_t index) const {
    const auto root =
        settings_.kvc2_root_path.empty() ? std::filesystem::path(".")
                                         : std::filesystem::path(settings_.kvc2_root_path);
    std::filesystem::create_directories(root);
    return (root / ("sched_ext_" + cache_name + "_" + std::to_string(index) + ".pt"))
        .string();
  }

  void save_caches() const {
    for (size_t idx = 0; idx < context_.k_cache.size(); ++idx) {
      auto cpu_tensor = context_.k_cache[idx].detach().to(torch::kCPU);
      torch::save(cpu_tensor, cache_file("k_cache", idx));
    }
    for (size_t idx = 0; idx < context_.v_cache.size(); ++idx) {
      auto cpu_tensor = context_.v_cache[idx].detach().to(torch::kCPU);
      torch::save(cpu_tensor, cache_file("v_cache", idx));
    }
  }

  void load_caches() {
    for (size_t idx = 0; idx < context_.k_cache.size(); ++idx) {
      const auto path = cache_file("k_cache", idx);
      if (!std::filesystem::exists(path)) {
        continue;
      }
      torch::Tensor loaded;
      torch::load(loaded, path);
      context_.k_cache[idx].copy_(
          loaded.to(context_.k_cache[idx].device(), context_.k_cache[idx].dtype()));
    }
    for (size_t idx = 0; idx < context_.v_cache.size(); ++idx) {
      const auto path = cache_file("v_cache", idx);
      if (!std::filesystem::exists(path)) {
        continue;
      }
      torch::Tensor loaded;
      torch::load(loaded, path);
      context_.v_cache[idx].copy_(
          loaded.to(context_.v_cache[idx].device(), context_.v_cache[idx].dtype()));
    }
  }

  void release_blocks(const torch::Tensor &block_index) {
    auto block_values = block_index.to(torch::kCPU).to(torch::kInt32);
    auto accessor = block_values.accessor<int32_t, 1>();
    for (int64_t idx = 0; idx < block_values.size(0); ++idx) {
      const int block = accessor[idx];
      if (std::find(free_blocks_.begin(), free_blocks_.end(), block) == free_blocks_.end()) {
        free_blocks_.push_back(block);
      }
    }
    std::sort(free_blocks_.begin(), free_blocks_.end());
  }

  BatchQueryTodo build_batch() const {
    BatchQueryTodo batch;
    std::vector<const ActiveQuery *> active_queries;
    active_queries.reserve(queries_.size());
    for (const auto &query : queries_) {
      active_queries.push_back(&query);
    }
    std::sort(active_queries.begin(), active_queries.end(),
              [](const ActiveQuery *lhs, const ActiveQuery *rhs) {
                if (lhs->arrival_order != rhs->arrival_order) {
                  return lhs->arrival_order < rhs->arrival_order;
                }
                return lhs->id < rhs->id;
              });

    const size_t max_prefill_tasks = 2;
    const int chunk_size =
        std::max<int>(static_cast<int>(settings_.recommended_chunk_prefill_token_count), 1);
    std::vector<const ActiveQuery *> prefill_queries;
    std::vector<const ActiveQuery *> decode_queries;

    for (const auto *query : active_queries) {
      if (query->status == "prefill" && prefill_queries.size() < max_prefill_tasks) {
        prefill_queries.push_back(query);
        continue;
      }
      if (query->status == "decode") {
        decode_queries.push_back(query);
      }
    }

    const int remaining_decode_slots = std::max<int>(
        static_cast<int>(settings_.max_batch_size) - static_cast<int>(prefill_queries.size()),
        0);
    if (static_cast<int>(decode_queries.size()) > remaining_decode_slots) {
      decode_queries.resize(static_cast<size_t>(remaining_decode_slots));
    }

    std::vector<const ActiveQuery *> selected = prefill_queries;
    selected.insert(selected.end(), decode_queries.begin(), decode_queries.end());
    if (selected.empty()) {
      return batch;
    }

    std::vector<QueryID> selected_decode_ids;
    for (const auto *query : selected) {
      batch.query_ids.push_back(query->id);
      batch.query_tokens.push_back(query->query_tensor.clone());
      batch.query_lengths.push_back(static_cast<TokenLength>(query->query_length));
      batch.block_indexes.push_back(query->block_index.clone());
      batch.sample_options.push_back(query->sample_options);
      batch.stop_criteria.push_back(query->stop_criteria);
    }

    for (const auto *query : prefill_queries) {
      const int remaining_prompt = std::max(query->query_length - query->active_position, 0);
      if (remaining_prompt <= 0) {
        continue;
      }
      const int length = std::min(remaining_prompt, chunk_size);
      batch.prefill_mini_batches.emplace_back(
          query->id, static_cast<TokenLength>(query->active_position),
          static_cast<TokenLength>(length));
    }

    for (const auto *query : decode_queries) {
      selected_decode_ids.push_back(query->id);
    }
    if (!selected_decode_ids.empty()) {
      batch.decode_mini_batches.push_back(selected_decode_ids);
    }
    return batch;
  }

  std::vector<ActiveQuery>::iterator find_query(QueryID query_id) {
    return std::find_if(queries_.begin(), queries_.end(),
                        [query_id](const ActiveQuery &query) {
                          return query.id == query_id;
                        });
  }

  Settings settings_;
  InferenceContext context_;
  std::vector<ActiveQuery> queries_;
  QueryID next_query_id_ = 1;
  int arrival_order_ = 0;
  std::vector<int> free_blocks_;
  bool stop_requested_ = false;
  mutable std::recursive_mutex mutex_;
};

std::shared_ptr<Scheduler> create_scheduler(const Settings &settings) {
  auto scheduler = std::make_shared<Scheduler>();
  scheduler->init(settings);
  return scheduler;
}

} // namespace scheduler

PYBIND11_MODULE(sched_ext, m) {
  py::class_<scheduler::ModelSettings>(m, "ModelSettings")
      .def(py::init<>())
      .def_readwrite("model_path", &scheduler::ModelSettings::model_path)
      .def_readwrite("params_count", &scheduler::ModelSettings::params_count)
      .def_readwrite("layer_count", &scheduler::ModelSettings::layer_count)
      .def_readwrite("num_k_heads", &scheduler::ModelSettings::num_k_heads)
      .def_readwrite("k_head_dim", &scheduler::ModelSettings::k_head_dim)
      .def_readwrite("bytes_per_params", &scheduler::ModelSettings::bytes_per_params)
      .def_readwrite("bytes_per_kv_cache_element",
                     &scheduler::ModelSettings::bytes_per_kv_cache_element)
      .def("params_size", &scheduler::ModelSettings::params_size)
      .def("bytes_per_token_kv_cache",
           &scheduler::ModelSettings::bytes_per_token_kv_cache)
      .def(py::pickle(
          [](const scheduler::ModelSettings &self) {
            return py::make_tuple(
                self.model_path, self.params_count, self.layer_count,
                self.num_k_heads, self.k_head_dim, self.bytes_per_params,
                self.bytes_per_kv_cache_element);
          },
          [](py::tuple t) {
            if (t.size() != 7) {
              throw std::runtime_error("Invalid ModelSettings state");
            }
            scheduler::ModelSettings ms;
            ms.model_path = t[0].cast<std::string>();
            ms.params_count = t[1].cast<size_t>();
            ms.layer_count = t[2].cast<size_t>();
            ms.num_k_heads = t[3].cast<size_t>();
            ms.k_head_dim = t[4].cast<size_t>();
            ms.bytes_per_params = t[5].cast<double>();
            ms.bytes_per_kv_cache_element = t[6].cast<double>();
            return ms;
          }));

  py::class_<scheduler::SampleOptions>(m, "SampleOptions")
      .def(py::init<>())
      .def_readwrite("temperature", &scheduler::SampleOptions::temperature)
      .def_readwrite("top_p", &scheduler::SampleOptions::top_p)
      .def(py::pickle(
          [](const scheduler::SampleOptions &self) {
            return py::make_tuple(self.temperature, self.top_p);
          },
          [](py::tuple t) {
            if (t.size() != 2) {
              throw std::runtime_error("Invalid SampleOptions state");
            }
            scheduler::SampleOptions options;
            options.temperature = t[0].cast<double>();
            options.top_p = t[1].cast<double>();
            return options;
          }));

  py::class_<scheduler::Settings>(m, "Settings")
      .def(py::init<>())
      .def_readwrite("model_name", &scheduler::Settings::model_name)
      .def_readwrite("quant_type", &scheduler::Settings::quant_type)
      .def_readwrite("model_settings", &scheduler::Settings::model_settings)
      .def_readwrite("page_size", &scheduler::Settings::page_size)
      .def_readwrite("gpu_device_id", &scheduler::Settings::gpu_device_id)
      .def_readwrite("gpu_memory_size", &scheduler::Settings::gpu_memory_size)
      .def_readwrite("memory_utilization_percentage",
                     &scheduler::Settings::memory_utilization_percentage)
      .def_readwrite("max_batch_size", &scheduler::Settings::max_batch_size)
      .def_readwrite("recommended_chunk_prefill_token_count",
                     &scheduler::Settings::recommended_chunk_prefill_token_count)
      .def_readwrite("sample_options", &scheduler::Settings::sample_options)
      .def_readwrite("sched_metrics_port", &scheduler::Settings::sched_metrics_port)
      .def_readwrite("gpu_only", &scheduler::Settings::gpu_only)
      .def_readwrite("use_self_defined_head_dim",
                     &scheduler::Settings::use_self_defined_head_dim)
      .def_readwrite("self_defined_head_dim",
                     &scheduler::Settings::self_defined_head_dim)
      .def_readwrite("full_kv_cache_on_each_gpu",
                     &scheduler::Settings::full_kv_cache_on_each_gpu)
      .def_readwrite("k_cache_on", &scheduler::Settings::k_cache_on)
      .def_readwrite("v_cache_on", &scheduler::Settings::v_cache_on)
      .def_readwrite("kvc2_config_path", &scheduler::Settings::kvc2_config_path)
      .def_readwrite("kvc2_root_path", &scheduler::Settings::kvc2_root_path)
      .def_readwrite("memory_pool_size_GB",
                     &scheduler::Settings::memory_pool_size_GB)
      .def_readwrite("evict_count", &scheduler::Settings::evict_count)
      .def_readwrite("strategy_name", &scheduler::Settings::strategy_name)
      .def_readwrite("kvc2_metrics_port", &scheduler::Settings::kvc2_metrics_port)
      .def_readwrite("load_from_disk", &scheduler::Settings::load_from_disk)
      .def_readwrite("save_to_disk", &scheduler::Settings::save_to_disk)
      .def_readwrite("accelerator_backend",
                     &scheduler::Settings::accelerator_backend)
      .def_readwrite("gpu_device_count", &scheduler::Settings::gpu_device_count)
      .def_readwrite("total_kvcache_pages",
                     &scheduler::Settings::total_kvcache_pages)
      .def_readwrite("devices", &scheduler::Settings::devices)
      .def("auto_derive", &scheduler::Settings::auto_derive);

  py::class_<scheduler::BatchQueryTodo>(m, "BatchQueryTodo")
      .def(py::init<>())
      .def_readwrite("query_ids", &scheduler::BatchQueryTodo::query_ids)
      .def_readwrite("query_tokens", &scheduler::BatchQueryTodo::query_tokens)
      .def_readwrite("query_lengths", &scheduler::BatchQueryTodo::query_lengths)
      .def_readwrite("block_indexes", &scheduler::BatchQueryTodo::block_indexes)
      .def_readwrite("attn_masks", &scheduler::BatchQueryTodo::attn_masks)
      .def_readwrite("rope_ranges", &scheduler::BatchQueryTodo::rope_ranges)
      .def_readwrite("sample_options", &scheduler::BatchQueryTodo::sample_options)
      .def_readwrite("prefill_mini_batches",
                     &scheduler::BatchQueryTodo::prefill_mini_batches)
      .def_readwrite("decode_mini_batches",
                     &scheduler::BatchQueryTodo::decode_mini_batches)
      .def_readwrite("stop_criteria", &scheduler::BatchQueryTodo::stop_criteria)
      .def("debug", &scheduler::BatchQueryTodo::debug)
      .def("empty", &scheduler::BatchQueryTodo::empty)
      .def(py::pickle(
          [](const scheduler::BatchQueryTodo &self) {
            return py::make_tuple(
                self.query_ids, self.query_tokens, self.query_lengths,
                self.block_indexes, self.attn_masks, self.rope_ranges,
                self.sample_options, self.prefill_mini_batches,
                self.decode_mini_batches, self.stop_criteria);
          },
          [](py::tuple t) {
            if (t.size() != 10) {
              throw std::runtime_error("Invalid BatchQueryTodo state");
            }
            scheduler::BatchQueryTodo batch;
            batch.query_ids = t[0].cast<std::vector<scheduler::QueryID>>();
            batch.query_tokens = t[1].cast<std::vector<torch::Tensor>>();
            batch.query_lengths = t[2].cast<std::vector<scheduler::TokenLength>>();
            batch.block_indexes = t[3].cast<std::vector<torch::Tensor>>();
            batch.attn_masks = t[4].cast<std::optional<torch::Tensor>>();
            batch.rope_ranges = t[5].cast<std::optional<torch::Tensor>>();
            batch.sample_options = t[6].cast<std::vector<scheduler::SampleOptions>>();
            batch.prefill_mini_batches = t[7].cast<std::vector<scheduler::PrefillTask>>();
            batch.decode_mini_batches =
                t[8].cast<std::vector<std::vector<scheduler::QueryID>>>();
            batch.stop_criteria =
                t[9].cast<std::vector<std::vector<std::vector<int>>>>();
            return batch;
          }));

  py::class_<scheduler::QueryUpdate>(m, "QueryUpdate")
      .def(py::init<>())
      .def_readwrite("id", &scheduler::QueryUpdate::id)
      .def_readwrite("ok", &scheduler::QueryUpdate::ok)
      .def_readwrite("is_prefill", &scheduler::QueryUpdate::is_prefill)
      .def_readwrite("decode_done", &scheduler::QueryUpdate::decode_done)
      .def_readwrite("active_position", &scheduler::QueryUpdate::active_position)
      .def_readwrite("generated_token", &scheduler::QueryUpdate::generated_token)
      .def("debug", &scheduler::QueryUpdate::debug)
      .def(py::pickle(
          [](const scheduler::QueryUpdate &self) {
            return py::make_tuple(self.id, self.ok, self.is_prefill,
                                  self.decode_done, self.active_position,
                                  self.generated_token);
          },
          [](py::tuple t) {
            if (t.size() != 6) {
              throw std::runtime_error("Invalid QueryUpdate state");
            }
            scheduler::QueryUpdate update;
            update.id = t[0].cast<scheduler::QueryID>();
            update.ok = t[1].cast<bool>();
            update.is_prefill = t[2].cast<bool>();
            update.decode_done = t[3].cast<bool>();
            update.active_position = t[4].cast<scheduler::TokenLength>();
            update.generated_token = t[5].cast<scheduler::Token>();
            return update;
          }));

  py::class_<scheduler::InferenceContext>(m, "InferenceContext")
      .def(py::init<>())
      .def_readwrite("k_cache", &scheduler::InferenceContext::k_cache)
      .def_readwrite("v_cache", &scheduler::InferenceContext::v_cache);

  py::class_<scheduler::QueryAdd>(m, "QueryAdd")
      .def(py::init<>())
      .def_readwrite("query_token", &scheduler::QueryAdd::query_token)
      .def_readwrite("query_length", &scheduler::QueryAdd::query_length)
      .def_readwrite("estimated_length", &scheduler::QueryAdd::estimated_length)
      .def_readwrite("sample_options", &scheduler::QueryAdd::sample_options)
      .def_readwrite("user_id", &scheduler::QueryAdd::user_id)
      .def_readwrite("SLO_TTFT_ms", &scheduler::QueryAdd::SLO_TTFT_ms)
      .def_readwrite("SLO_TBT_ms", &scheduler::QueryAdd::SLO_TBT_ms)
      .def_readwrite("stop_criteria", &scheduler::QueryAdd::stop_criteria)
      .def("serialize",
           [](const scheduler::QueryAdd &self) {
             return scheduler::pickle_dumps(py::cast(self));
           })
      .def_static("deserialize",
                  [](const py::bytes &payload) {
                    return scheduler::pickle_loads<scheduler::QueryAdd>(payload);
                  })
      .def(py::pickle(
          [](const scheduler::QueryAdd &self) {
            return py::make_tuple(self.query_token, self.query_length,
                                  self.estimated_length, self.sample_options,
                                  self.user_id, self.SLO_TTFT_ms,
                                  self.SLO_TBT_ms, self.stop_criteria);
          },
          [](py::tuple t) {
            if (t.size() != 8) {
              throw std::runtime_error("Invalid QueryAdd state");
            }
            scheduler::QueryAdd query;
            query.query_token = t[0].cast<std::vector<scheduler::Token>>();
            query.query_length = t[1].cast<scheduler::TokenLength>();
            query.estimated_length = t[2].cast<scheduler::TokenLength>();
            query.sample_options = t[3].cast<scheduler::SampleOptions>();
            query.user_id = t[4].cast<int64_t>();
            query.SLO_TTFT_ms = t[5].cast<int>();
            query.SLO_TBT_ms = t[6].cast<int>();
            query.stop_criteria = t[7].cast<std::vector<std::vector<int>>>();
            return query;
          }));

  py::class_<scheduler::Scheduler, std::shared_ptr<scheduler::Scheduler>>(m, "Scheduler")
      .def("run", &scheduler::Scheduler::run)
      .def("stop", &scheduler::Scheduler::stop)
      .def("add_query", &scheduler::Scheduler::add_query)
      .def("cancel_query", &scheduler::Scheduler::cancel_query)
      .def("cancel", &scheduler::Scheduler::cancel)
      .def("update_last_batch", &scheduler::Scheduler::update_last_batch)
      .def("get_inference_context", &scheduler::Scheduler::get_inference_context);

  m.def("create_scheduler", &scheduler::create_scheduler);
}
