// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2019-2025, The OpenROAD Authors


%{
#include "grt/GlobalRouter.h"
#include "GrouteRenderer.h"
#include "FastRouteRenderer.h"
#include "ord/OpenRoad.hh"
#include "sta/Liberty.hh"
#ifdef GRT_CUDA_OVERFLOW
#include "OverflowCuda.h"
#endif

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ord {
// Defined in OpenRoad.i
grt::GlobalRouter* getGlobalRouter();
}

using ord::getGlobalRouter;
using sta::LibertyPort;
%}

%include "../../Exception.i"

%ignore grt::GlobalRouter::init;
%ignore grt::GlobalRouter::initDebugFastRoute;
%ignore grt::GlobalRouter::getDebugFastRoute;
%ignore grt::GlobalRouter::setRenderer;

%import <stl.i>
%import <std_vector.i>
%template(vector_int) std::vector<int>;

%inline %{

namespace grt {

bool
have_routes()
{
  return getGlobalRouter()->haveRoutes();
}

bool
have_detailed_routes()
{
  return getGlobalRouter()->haveDetailedRoutes();
}

void
set_capacity_adjustment(float adjustment)
{
  getGlobalRouter()->setAdjustment(adjustment);
}

void
add_layer_adjustment(int layer, float reductionPercentage)
{
  getGlobalRouter()->addLayerAdjustment(layer, reductionPercentage);
}

void
add_region_adjustment(int minX,
                           int minY,
                           int maxX,
                           int maxY,
                           int layer,
                           float reductionPercentage)
{
  getGlobalRouter()->addRegionAdjustment(
      minX, minY, maxX, maxY, layer, reductionPercentage);
}

void
set_verbose(bool v)
{
  getGlobalRouter()->setVerbose(v);
}

void
set_congestion_iterations(int iterations)
{
  getGlobalRouter()->setCongestionIterations(iterations);
}

void
set_congestion_report_iter_step(int congestion_report_iter_step)
{
  getGlobalRouter()->setCongestionReportIterStep(congestion_report_iter_step);
}

void set_congestion_report_file (const char * file_name)
{
  getGlobalRouter()->setCongestionReportFile(file_name);
}

void
set_grid_origin(int x, int y)
{
  getGlobalRouter()->setGridOrigin(x, y);
}

void
set_allow_congestion(bool allowCongestion)
{
  getGlobalRouter()->setAllowCongestion(allowCongestion);
}

void
set_resistance_aware(bool resistance_aware)
{
  getGlobalRouter()->setResistanceAware(resistance_aware);
}

void
set_critical_nets_percentage(float criticalNetsPercentage)
{
  getGlobalRouter()->setCriticalNetsPercentage(criticalNetsPercentage);
}

void
set_macro_extension(int macroExtension)
{
  getGlobalRouter()->setMacroExtension(macroExtension);
}

void
set_seed(int seed)
{
  getGlobalRouter()->setSeed(seed);
}

void
set_capacities_perturbation_percentage(float percentage)
{
  getGlobalRouter()->setCapacitiesPerturbationPercentage(percentage);
}

void
set_perturbation_amount(int perturbation)
{
  getGlobalRouter()->setPerturbationAmount(perturbation);
}

void
set_use_cugr(bool use_cugr)
{
  getGlobalRouter()->setUseCUGR(use_cugr);
}

void
set_skip_large_fanout(int skip_large_fanout)
{
  getGlobalRouter()->setSkipLargeFanoutNets(skip_large_fanout);
}

void
set_infinite_cap(bool infinite_capacity)
{
  getGlobalRouter()->setInfiniteCapacity(infinite_capacity);
}

void start_incremental()
{
  getGlobalRouter()->startIncremental();
}

void end_incremental()
{
  // Save guides by default when ending incremental routing from Tcl interface.
  getGlobalRouter()->endIncremental(true);
}

void
global_route()
{
  getGlobalRouter()->globalRoute(true);
}

std::vector<int>
route_layer_lengths(odb::dbNet* db_net)
{
  return getGlobalRouter()->routeLayerLengths(db_net);
}

int
repair_antennas(odb::dbMTerm* diode_mterm, int iterations, float ratio_margin, bool jumper_only, bool diode_only)
{
  const int num_threads = ord::OpenRoad::openRoad()->getThreadCount();
  return getGlobalRouter()->repairAntennas(diode_mterm, iterations, ratio_margin, jumper_only, diode_only, num_threads);
}

void
add_net_to_route(odb::dbNet* net)
{
  getGlobalRouter()->addNetToRoute(net);
}

void
highlight_net_route(odb::dbNet *net, bool show_pin_locations)
{
  if (!gui::Gui::enabled()) {
    return;
  }

  GlobalRouter* router = getGlobalRouter();
  if (router->getRenderer() == nullptr) {
    router->setRenderer(std::make_unique<GrouteRenderer>(router, router->db()->getTech()));
  }

  router->getRenderer()->highlightRoute(net, show_pin_locations);
}

void
read_guides(const char* fileName)
{
  getGlobalRouter()->readGuides(fileName);
}

void set_global_route_debug_cmd(const odb::dbNet *net,
                                bool steinerTree,
                                bool rectilinearSTree,
                                bool tree2D,
                                bool tree3D)
{
  if (!gui::Gui::enabled()) {
    return;
  }

  GlobalRouter* global_router = getGlobalRouter();
  if (global_router->getDebugFastRoute() == nullptr) {
    global_router->initDebugFastRoute(std::make_unique<FastRouteRenderer>(
      global_router->db()->getTech()));
  }
  getGlobalRouter()->setDebugNet(net);
  getGlobalRouter()->setDebugSteinerTree(steinerTree);
  getGlobalRouter()->setDebugRectilinearSTree(rectilinearSTree);
  getGlobalRouter()->setDebugTree2D(tree2D);
  getGlobalRouter()->setDebugTree3D(tree3D);
}

void set_global_route_debug_stt_input_filename(const char* file_name)
{
  getGlobalRouter()->setSttInputFilename(file_name);
}

void create_wl_report_file(const char* file_name, bool verbose)
{
  getGlobalRouter()->createWLReportFile(file_name, verbose);
}

void report_net_wire_length(odb::dbNet* net,
                            bool global_route,
                            bool detailed_route,
                            bool verbose,
                            const char* file_name)
{
  getGlobalRouter()->reportNetWireLength(
      net, global_route, detailed_route, verbose, file_name);
}

void
clear_route_guides()
{
  if (auto* renderer = getGlobalRouter()->getRenderer()) {
    renderer->clearRoute();
  }
}

void
report_layer_wire_lengths(bool global_route, bool detailed_route)
{
  getGlobalRouter()->reportLayerWireLengths(global_route, detailed_route);
}

void write_segments(const char* file_name)
{
  getGlobalRouter()->writeSegments(file_name);
}

void read_segments(const char* file_name)
{
  getGlobalRouter()->readSegments(file_name);
}

void write_pin_locations(const char* file_name)
{
  getGlobalRouter()->writePinLocations(file_name);
}

void report_gpu_gr_overflow(bool verbose_grid, const char* backend_arg)
{
  const std::string requested_backend
      = backend_arg != nullptr ? backend_arg : "auto";
  const bool require_gpu = requested_backend == "gpu";
  const bool force_cpu = requested_backend == "cpu";
  if (requested_backend != "auto" && requested_backend != "gpu"
      && requested_backend != "cpu") {
    throw std::runtime_error(
        "report_gpu_gr_overflow backend must be cpu, gpu, or auto.");
  }

  auto* router = getGlobalRouter();
  auto* db = router->db();
  if (db == nullptr || db->getChip() == nullptr
      || db->getChip()->getBlock() == nullptr) {
    return;
  }

  auto* block = db->getChip()->getBlock();
  auto* gcell_grid = block->getGCellGrid();
  auto* tech = block->getTech();
  if (gcell_grid == nullptr || tech == nullptr) {
    return;
  }

  std::vector<odb::dbTechLayer*> layers;
  for (auto* layer : tech->getLayers()) {
    if (layer->getRoutingLevel() > 0) {
      layers.push_back(layer);
    }
  }

  std::vector<int> grid_x;
  std::vector<int> grid_y;
  gcell_grid->getGridX(grid_x);
  gcell_grid->getGridY(grid_y);

  const size_t x_count = grid_x.size();
  const size_t y_count = grid_y.size();
  const size_t cell_count = x_count * y_count;
  std::vector<float> capacities(cell_count, 0.0F);
  std::vector<float> usages(cell_count, 0.0F);

  for (uint32_t x = 0; x < x_count; ++x) {
    for (uint32_t y = 0; y < y_count; ++y) {
      const size_t index = x * y_count + y;
      for (auto* layer : layers) {
        capacities[index] += gcell_grid->getCapacity(layer, x, y);
        usages[index] += gcell_grid->getUsage(layer, x, y);
      }
    }
  }

  bool used_cuda = false;
  std::string fallback_reason;
  double total_overflow = 0.0;
  float max_overflow = 0.0F;
  std::vector<float> congestions;
  std::vector<float> overflows;
#ifdef GRT_CUDA_OVERFLOW
  if (!force_cpu) {
    std::string cuda_error;
    if (verbose_grid) {
      used_cuda = computeOverflowCuda(
          capacities, usages, congestions, overflows, cuda_error);
    } else {
      used_cuda = computeOverflowSummaryCuda(
          capacities, usages, total_overflow, max_overflow, cuda_error);
    }
    if (!used_cuda && !cuda_error.empty()) {
      fallback_reason = cuda_error;
      if (require_gpu) {
        throw std::runtime_error("CUDA overflow analysis failed: "
                                 + cuda_error);
      }
      std::cerr << "[WARNING GRT-3002] CUDA overflow analysis fallback: "
                << cuda_error << std::endl;
    }
  }
#else
  if (require_gpu) {
    throw std::runtime_error(
        "CUDA overflow analysis requested, but OpenROAD was not built with "
        "GRT_CUDA_OVERFLOW.");
  }
  if (!force_cpu) {
    fallback_reason = "OpenROAD was not built with GRT_CUDA_OVERFLOW";
  }
#endif

  if (!used_cuda) {
    if (verbose_grid) {
      congestions.resize(cell_count);
      overflows.resize(cell_count);
    }
    for (size_t index = 0; index < cell_count; ++index) {
      const float capacity = capacities[index];
      const float usage = usages[index];
      const float overflow = usage - capacity;
      const float clamped_overflow = overflow > 0.0F ? overflow : 0.0F;
      total_overflow += clamped_overflow;
      max_overflow = std::max(max_overflow, clamped_overflow);
      if (verbose_grid) {
        congestions[index]
            = capacity > 0.0F ? (usage * 100.0F) / capacity : 0.0F;
        overflows[index] = clamped_overflow;
      }
    }
  }

  if (used_cuda && verbose_grid) {
    for (float overflow : overflows) {
      total_overflow += overflow;
      max_overflow = std::max(max_overflow, overflow);
    }
  }

  std::cout << std::setprecision(12);
  std::cout << "gr_overflow_backend_requested: " << requested_backend
            << std::endl;
  std::cout << "gr_overflow_backend: " << (used_cuda ? "gpu" : "cpu")
            << std::endl;
  if (!used_cuda && !fallback_reason.empty()) {
    std::cout << "gr_overflow_fallback_reason: " << fallback_reason
              << std::endl;
  }
  std::cout << "gpu_gr_overflow_accelerated: " << (used_cuda ? 1 : 0)
            << std::endl;
  if (!verbose_grid) {
    std::cout << "max_gr_overflow: " << max_overflow << std::endl;
    std::cout << "total_gr_overflow: " << total_overflow << std::endl;
    return;
  }

  std::cout << "Start Global Routing Results Analysis ..." << std::endl;
  for (uint32_t x = 0; x < x_count; ++x) {
    for (uint32_t y = 0; y < y_count; ++y) {
      const size_t index = x * y_count + y;
      std::cout << x << " " << y << " " << capacities[index] << " "
                << usages[index] << " " << congestions[index] << std::endl;
    }
  }
  std::cout << "End Global Routing Results Analysis ..." << std::endl;
}

odb::dbObject* iterm_to_object(odb::dbITerm* iterm)
{
  return (odb::dbObject*) iterm;
}

odb::dbObject* bterm_to_object(odb::dbBTerm* bterm)
{
  return (odb::dbObject*) bterm;
}

float estimate_path_resistance(odb::dbObject* pin1,
                                 odb::dbObject* pin2,
                                 bool verbose = false)
{
  return getGlobalRouter()->estimatePathResistance(pin1, pin2, verbose);
}

float estimate_path_resistance(odb::dbObject* pin1,
				 odb::dbObject* pin2,
				 odb::dbTechLayer* layer1,
				 odb::dbTechLayer* layer2,
				 bool verbose = false)
{
  return getGlobalRouter()->estimatePathResistance(
    pin1, pin2, layer1, layer2, verbose);
}

} // namespace

%} // inline
