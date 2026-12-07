/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>

#include "device/device.h"
#include "integrator/denoiser.h"
#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "session/buffers.h"
#include "session/session.h"

#include "util/args.h"
#include "util/log.h"
#include "util/path.h"
#include "util/progress.h"
#include "util/string.h"
#include "util/system.h"
#include "util/time.h"
#include "util/transform.h"
#include "util/unique_ptr.h"
#include "util/photara_version.h"
#include "util/version.h"

#ifdef WITH_USD
#  include "hydra/file_reader.h"
#endif

#include "app/photara_sequence.h"
#include "app/photara_xml.h"
#include "realtime/frame_scheduler.h"
#include "app/oiio_output_driver.h"

#ifdef WITH_CYCLES_STANDALONE_GUI
#  include "opengl/display_driver.h"
#  include "opengl/window.h"
#endif

CCL_NAMESPACE_BEGIN

struct Options {
  unique_ptr<Session> session;
  Scene *scene;
  string filepath;
  int width, height;
  bool realtime = false;
  int samples_per_frame = 1;
  int frame_index = 0;
  bool use_neeat = true;
  string texture_lod;
  SceneParams scene_params;
  SessionParams session_params;
  bool quiet;
  bool show_help, interactive, pause;
  string output_filepath;
  string output_pass;
  string sequence_filepath;
  string mesh_cache_directory;
  bool dlss = false;
} options;

static void session_print(const string &str)
{
  /* print with carriage return to overwrite previous */
  printf("\r%s", str.c_str());

  /* add spaces to overwrite longer previous print */
  static int maxlen = 0;
  const int len = str.size();
  maxlen = max(len, maxlen);

  for (int i = len; i < maxlen; i++) {
    printf(" ");
  }

  /* flush because we don't write an end of line */
  fflush(stdout);
}

static void session_print_status()
{
  string status;
  string substatus;

  /* get status */
  const double progress = options.session->progress.get_progress();
  options.session->progress.get_status(status, substatus);

  if (!substatus.empty()) {
    status += ": " + substatus;
  }

  /* print status */
  status = string_printf("Progress %05.2f   %s", progress * 100, status.c_str());
  session_print(status);
}

static BufferParams &session_buffer_params()
{
  static BufferParams buffer_params;
  buffer_params.width = options.width;
  buffer_params.height = options.height;
  buffer_params.full_width = options.width;
  buffer_params.full_height = options.height;

  return buffer_params;
}

static void scene_init()
{
  options.scene = options.session->scene.get();

  /* Read XML or USD */
#ifdef WITH_USD
  if (!string_endswith(string_to_lower(options.filepath), ".xml")) {
    HD_CYCLES_NS::HdCyclesFileReader::read(options.session.get(), options.filepath.c_str());
  }
  else
#endif
  {
    xml_read_file(options.scene, options.filepath.c_str());
  }

  if (!options.sequence_filepath.empty()) {
    options.scene->params.bvh_type = BVH_TYPE_DYNAMIC;
  }
  if (options.dlss) {
    options.scene->integrator->set_use_denoise(true);
    options.scene->integrator->set_denoiser_type(DENOISER_DLSS);
    options.scene->integrator->set_use_pixel_jitter(true);
  }

  if (!options.texture_lod.empty()) {
    options.scene->integrator->set_texture_lod_method(
        options.texture_lod == "RAY_CONES" ? TEXTURE_LOD_RAY_CONES : TEXTURE_LOD_RAY_DIFFERENTIALS);
  }
  if (options.realtime) {
    options.scene->integrator->set_use_adaptive_sampling(false);
  }

  /* Camera width/height override? */
  if (!(options.width == 0 || options.height == 0)) {
    options.scene->camera->set_full_width(options.width);
    options.scene->camera->set_full_height(options.height);
  }
  else {
    options.width = options.scene->camera->get_full_width();
    options.height = options.scene->camera->get_full_height();
  }

  /* Calculate Viewplane */
  options.scene->camera->compute_auto_viewplane();
}

static void session_init()
{
  options.output_pass = "combined";
  options.scene_params.auto_texture_cache = true;
  options.scene_params.texture_cache_path = "photara_tx";
  options.session = make_unique<Session>(options.session_params, options.scene_params);

#ifdef WITH_CYCLES_STANDALONE_GUI
  if (!options.session_params.background) {
    options.session->set_display_driver(make_unique<OpenGLDisplayDriver>(
        window_opengl_context_enable, window_opengl_context_disable));
  }
#endif

  if (!options.output_filepath.empty()) {
    options.session->set_output_driver(make_unique<OIIOOutputDriver>(
        options.output_filepath, options.output_pass, session_print));
  }

  if (options.session_params.background && !options.quiet) {
    options.session->progress.set_update_callback([] { session_print_status(); });
  }
#ifdef WITH_CYCLES_STANDALONE_GUI
  else {
    options.session->progress.set_update_callback([] { window_redraw(); });
  }
#endif

  /* load scene */
  scene_init();

  /* add pass for output. */
  Pass *pass = options.scene->create_node<Pass>();
  pass->set_name(ustring(options.output_pass.c_str()));
  pass->set_type(PASS_COMBINED);

  if (options.sequence_filepath.empty()) {
    options.session->reset(options.session_params, session_buffer_params());
    options.session->start();
  }
}

static bool render_sequence()
{
  std::ifstream input(options.sequence_filepath);
  if (!input) {
    fprintf(stderr, "Cannot open the sequence manifest\n");
    return false;
  }
  std::map<string, Object *> objects;
  for (Object *object : options.scene->objects) {
    if (!object->name.empty()) {
      objects.emplace(object->name.string(), object);
    }
  }
  int frame;
  int previous = -1;
  const auto history = options.dlss ? std::make_shared<DenoiseTemporalHistory>() : nullptr;
  options.session->set_denoise_temporal_history(history);
  while (input >> frame) {
    const double start = time_dt();
    Transform matrix;
    size_t count;
    if (frame <= previous || !read_sequence_transform(input, matrix) || !(input >> count)) {
      fprintf(stderr, "Invalid sequence frame %d\n", frame);
      return false;
    }
    const bool consecutive = previous >= 0 && frame == previous + 1;
    if (!options.mesh_cache_directory.empty()) {
      const string path = path_join(options.mesh_cache_directory, string_printf("%04d.bin", frame));
      if (!update_sequence_meshes(path, objects, bool(history), consecutive, options.scene)) {
        fprintf(stderr, "Cannot apply mesh cache: %s\n", path.c_str());
        return false;
      }
    }
    if (history) {
      array<Transform> motion;
      motion.resize(3, matrix);
      motion[0] = consecutive ? options.scene->camera->get_matrix() : matrix;
      options.scene->camera->set_motion(motion);
      history->reset = !consecutive;
    }
    options.scene->camera->set_matrix(matrix);
    for (size_t i = 0; i < count; ++i) {
      string name;
      if (!(input >> std::quoted(name)) || !read_sequence_transform(input, matrix) ||
          !objects.contains(name))
      {
        fprintf(stderr, "Invalid object update in frame %d: %s\n", frame, name.c_str());
        return false;
      }
      Object *object = objects.at(name);
      if (history) {
        array<Transform> motion;
        motion.resize(3, matrix);
        motion[0] = consecutive ? object->get_tfm() : matrix;
        object->set_motion(motion);
      }
      object->set_tfm(matrix);
      object->tag_update(options.scene);
    }
    const string filename = string_printf("%s%04d.exr", options.output_filepath.c_str(), frame);
    options.session->set_output_driver(
        make_unique<OIIOOutputDriver>(filename, options.output_pass, session_print));
    const uint64_t dlss_frames = history ? history->dlss_frames : 0;
    options.session->reset(options.session_params, session_buffer_params());
    options.session->start();
    options.session->wait();
    if (options.session->progress.get_error()) {
      fprintf(stderr, "%s\n", options.session->progress.get_error_message().c_str());
      return false;
    }
    if (history && history->dlss_frames == dlss_frames) {
      fprintf(stderr, "DLSS did not complete on frame %d\n", frame);
      return false;
    }
    printf("\nFRAME_TIME %d %.6f\n", frame, time_dt() - start);
    fflush(stdout);
    previous = frame;
  }
  if (history) {
    printf("DLSS_FRAMES %llu REUSES %llu\n",
           static_cast<unsigned long long>(history->dlss_frames),
           static_cast<unsigned long long>(history->dlss_reuses));
  }
  return previous >= 0 && input.eof();
}

static void session_exit()
{
  if (options.session) {
    options.session.reset();
  }

  if (options.session_params.background && !options.quiet) {
    session_print("Finished Rendering.");
    printf("\n");
  }
}

#ifdef WITH_CYCLES_STANDALONE_GUI
static void display_info(Progress &progress)
{
  static double latency = 0.0;
  static double last = 0;
  const double elapsed = time_dt();
  string str;
  string interactive;

  latency = (elapsed - last);
  last = elapsed;

  double total_time;
  double sample_time;
  string status;
  string substatus;

  progress.get_time(total_time, sample_time);
  progress.get_status(status, substatus);
  const double progress_val = progress.get_progress();

  if (!substatus.empty()) {
    status += ": " + substatus;
  }

  interactive = options.interactive ? "On" : "Off";

  str = string_printf(
      "%s"
      "        Time: %.2f"
      "        Latency: %.4f"
      "        Progress: %05.2f"
      "        Average: %.4f"
      "        Interactive: %s",
      status.c_str(),
      total_time,
      latency,
      progress_val * 100,
      sample_time,
      interactive.c_str());

  window_display_info(str.c_str());

  if (options.show_help) {
    window_display_help();
  }
}

static void display()
{
  options.session->draw();

  display_info(options.session->progress);
}

static void motion(const int x, const int y, int button)
{
  if (options.interactive) {
    Transform matrix = options.session->scene->camera->get_matrix();

    /* Translate */
    if (button == 0) {
      const float3 translate = make_float3(x * 0.01f, -(y * 0.01f), 0.0f);
      matrix = matrix * transform_translate(translate);
    }

    /* Rotate */
    else if (button == 2) {
      const float4 r1 = make_float4((float)x * 0.1f, 0.0f, 1.0f, 0.0f);
      matrix = matrix * transform_rotate(DEG2RADF(r1.x), make_float3(r1.y, r1.z, r1.w));

      const float4 r2 = make_float4(y * 0.1f, 1.0f, 0.0f, 0.0f);
      matrix = matrix * transform_rotate(DEG2RADF(r2.x), make_float3(r2.y, r2.z, r2.w));
    }

    /* Update and Reset */
    options.session->scene->camera->set_matrix(matrix);
    options.session->scene->camera->need_flags_update = true;
    options.session->scene->camera->need_device_update = true;

    options.session->reset(options.session_params, session_buffer_params());
  }
}

static void resize(const int width, const int height)
{
  options.width = width;
  options.height = height;

  if (options.session) {
    /* Update camera */
    options.session->scene->camera->set_full_width(options.width);
    options.session->scene->camera->set_full_height(options.height);
    options.session->scene->camera->compute_auto_viewplane();
    options.session->scene->camera->need_flags_update = true;
    options.session->scene->camera->need_device_update = true;

    options.session->reset(options.session_params, session_buffer_params());
  }
}

static void keyboard(unsigned char key)
{
  /* Toggle help */
  if (key == 'h') {
    options.show_help = !(options.show_help);

    /* Reset */
  }
  else if (key == 'r') {
    options.session->reset(options.session_params, session_buffer_params());

    /* Cancel */
  }
  else if (key == 27) {  // escape
    options.session->progress.set_cancel("Canceled");

    /* Pause */
  }
  else if (key == 'p') {
    options.pause = !options.pause;
    options.session->set_pause(options.pause);
  }

  /* Interactive Mode */
  else if (key == 'i') {
    options.interactive = !(options.interactive);

    /* Navigation */
  }
  else if (options.interactive && (key == 'w' || key == 'a' || key == 's' || key == 'd')) {
    Transform matrix = options.session->scene->camera->get_matrix();
    float3 translate;

    if (key == 'w') {
      translate = make_float3(0.0f, 0.0f, 0.1f);
    }
    else if (key == 's') {
      translate = make_float3(0.0f, 0.0f, -0.1f);
    }
    else if (key == 'a') {
      translate = make_float3(-0.1f, 0.0f, 0.0f);
    }
    else if (key == 'd') {
      translate = make_float3(0.1f, 0.0f, 0.0f);
    }

    matrix = matrix * transform_translate(translate);

    /* Update and Reset */
    options.session->scene->camera->set_matrix(matrix);
    options.session->scene->camera->need_flags_update = true;
    options.session->scene->camera->need_device_update = true;

    options.session->reset(options.session_params, session_buffer_params());
  }

  /* Set Max Bounces */
  else if (options.interactive && (key == '0' || key == '1' || key == '2' || key == '3')) {
    int bounce;
    switch (key) {
      case '0':
        bounce = 0;
        break;
      case '1':
        bounce = 1;
        break;
      case '2':
        bounce = 2;
        break;
      case '3':
        bounce = 3;
        break;
      default:
        bounce = 0;
        break;
    }

    options.session->scene->integrator->set_max_bounce(bounce);

    options.session->reset(options.session_params, session_buffer_params());
  }
}
#endif

static void parse_int(OIIO::cspan<const char *> argv, int *i)
{
  assert(argv.size() == 2);
  *i = atoi(argv[1]);
}

static void parse_string(OIIO::cspan<const char *> argv, std::string *s)
{
  assert(argv.size() == 2);
  *s = argv[1];
}

static void options_parse(const int argc, const char **argv)
{
  options.width = 1024;
  options.height = 512;
  options.filepath = "";
  options.session = nullptr;
  options.quiet = false;
  options.session_params.use_auto_tile = false;
  options.session_params.tile_size = 0;

  /* device names */
  string device_names;
#ifdef WITH_METAL
  string devicename = "METAL";
#else
  string devicename = "OPTIX";
#endif
  bool list = false;

  /* List devices for which support is compiled in. */
  const vector<DeviceType> types = Device::available_types();
  for (const DeviceType type : types) {
    if (!device_names.empty()) {
      device_names += ", ";
    }

    device_names += Device::string_from_type(type);
  }

  /* shading system */
  string ssname = "svm";

  /* parse options */
  ArgParse ap;
  bool help = false;
  bool profile = false;
  bool version = false;
  string log_level;
  string render_mode = "REFERENCE";
  string light_sampler = "NEE_AT";

  ap.usage("photara_rs [options] file.xml");
  ap.arg("filename").hidden().action([&](auto argv) { options.filepath = argv[0]; });
  ap.arg("--device %s:DEVICE").help("Devices to use: " + device_names).action([&](auto argv) {
    parse_string(argv, &devicename);
  });
#ifdef WITH_OSL
  ap.arg("--shadingsys %s:SHADINGSYSTEM")
      .help("Shading system to use: svm, osl")
      .action([&](auto argv) { parse_string(argv, &ssname); });
#endif
  ap.arg("--background", &options.session_params.background)
      .help("Render in background, without user interface");
  ap.arg("--quiet", &options.quiet).help("In background mode, don't print progress messages");
  ap.arg("--samples %d:SAMPLES").help("Number of samples to render").action([&](auto argv) {
    parse_int(argv, &options.session_params.samples);
  });
  ap.arg("--texture-lod %s:METHOD").help("RAY_CONES (default) or RAY_DIFFERENTIALS")
      .action([&](auto argv) { parse_string(argv, &options.texture_lod); });
  ap.arg("--light-sampler %s:SAMPLER").help("RealTime light sampler: NEE_AT or LIGHT_TREE")
      .action([&](auto argv) { parse_string(argv, &light_sampler); });
  ap.arg("--render-mode %s:MODE").help("REFERENCE or experimental REALTIME baseline")
      .action([&](auto argv) { parse_string(argv, &render_mode); });
  ap.arg("--samples-per-frame %d:SPP").help("RealTime frame budget (1-64)")
      .action([&](auto argv) { parse_int(argv, &options.samples_per_frame); });
  ap.arg("--frame-index %d:FRAME").help("RealTime sample sequence frame (non-negative)")
      .action([&](auto argv) { parse_int(argv, &options.frame_index); });
  ap.arg("--output %s:OUTPUT").help("File path to write output image").action([&](auto argv) {
    parse_string(argv, &options.output_filepath);
  });
  ap.arg("--sequence %s:MANIFEST")
      .help("Render camera and object transforms in one background session; --output is a prefix")
      .action([&](auto argv) { parse_string(argv, &options.sequence_filepath); });
  ap.arg("--dlss", &options.dlss).help("Enable DLSS Ray Reconstruction");
  ap.arg("--mesh-cache %s:DIRECTORY")
      .help("Apply triangle mesh caches when rendering a sequence")
      .action([&](auto argv) { parse_string(argv, &options.mesh_cache_directory); });
  ap.arg("--threads %d:THREADS").help("Render threads").action([&](auto argv) {
    parse_int(argv, &options.session_params.threads);
  });
  ap.arg("--width %d:WIDTH").help("Image width in pixelx").action([&](auto argv) {
    parse_int(argv, &options.width);
  });
  ap.arg("--height %d:HEIGHT").help("Image height in pixel").action([&](auto argv) {
    parse_int(argv, &options.height);
  });
  ap.arg("--tile-size %d:TILE_SIZE").help("Tile size in pixels").action([&](auto argv) {
    parse_int(argv, &options.session_params.tile_size);
  });
  ap.arg("--list-devices", &list).help("List information about all available devices");
  ap.arg("--profile", &profile).help("Enable profile logging");
  ap.arg("--log-level %s:LEVEL")
      .help("Log verbosity: fatal, error, warning, info, stats, debug")
      .action([&](auto argv) { parse_string(argv, &log_level); });
  ap.arg("--help", &help).help("Print help message");
  ap.arg("--version", &version).help("Print version number");

  if (ap.parse_args(argc, argv) < 0) {
    fprintf(stderr, "%s\n", ap.geterror().c_str());
    ap.print_help();
    exit(EXIT_FAILURE);
  }

  if (!log_level.empty()) {
    log_level_set(log_level);
  }

  if (list) {
    const vector<DeviceInfo> devices = Device::available_devices();
    printf("Devices:\n");

    for (const DeviceInfo &info : devices) {
      printf("    %-10s%s%s%s\n",
             Device::string_from_type(info.type).c_str(),
             info.description.c_str(),
             (info.display_device) ? " (display)" : "",
             (info.meets_driver_requirement) ? "" : " (driver outdated)");
    }

    exit(EXIT_SUCCESS);
  }
  else if (version) {
    printf("photara_rs %s\n", PHOTARA_VERSION_STRING);
    exit(EXIT_SUCCESS);
  }
  else if (help || options.filepath.empty()) {
    ap.print_help();
    exit(EXIT_SUCCESS);
  }

  if (render_mode != "REFERENCE" && render_mode != "REALTIME") {
    fprintf(stderr, "Render mode must be REFERENCE or REALTIME\n");
    exit(EXIT_FAILURE);
  }
  if (light_sampler != "NEE_AT" && light_sampler != "LIGHT_TREE") {
    fprintf(stderr, "Light sampler must be NEE_AT or LIGHT_TREE\n");
    exit(EXIT_FAILURE);
  }
  if (!options.texture_lod.empty() && options.texture_lod != "RAY_CONES" &&
      options.texture_lod != "RAY_DIFFERENTIALS") {
    fprintf(stderr, "Texture LOD must be RAY_CONES or RAY_DIFFERENTIALS\n");
    exit(EXIT_FAILURE);
  }
  options.use_neeat = light_sampler == "NEE_AT";
  options.realtime = render_mode == "REALTIME";
  if (options.realtime) {
    if (options.samples_per_frame < 1 || options.samples_per_frame > 64 ||
        options.frame_index < 0) {
      fprintf(stderr, "Invalid RealTime sample budget or frame index\n");
      exit(EXIT_FAILURE);
    }
    photara::realtime::FrameScheduler frames;
    frames.configure(options.samples_per_frame);
    frames.seek(options.frame_index);
    options.session_params.samples = frames.sample_period;
    options.session_params.realtime_frame = true;
    options.session_params.use_neeat = options.use_neeat;
    options.session_params.use_sample_subset = true;
    options.session_params.sample_subset_offset = frames.offset();
    options.session_params.sample_subset_length = frames.samples();
  }

  options.session_params.use_profiling = profile;

  if (ssname == "osl") {
    options.scene_params.shadingsystem = SHADINGSYSTEM_OSL;
  }
  else if (ssname == "svm") {
    options.scene_params.shadingsystem = SHADINGSYSTEM_SVM;
  }

#ifndef WITH_CYCLES_STANDALONE_GUI
  options.session_params.background = true;
#endif
  if (!options.mesh_cache_directory.empty() && options.sequence_filepath.empty()) {
    fprintf(stderr, "--mesh-cache requires --sequence\n");
    exit(EXIT_FAILURE);
  }
  if (!options.sequence_filepath.empty() &&
      (!options.session_params.background || options.output_filepath.empty()))
  {
    fprintf(stderr, "A sequence requires --background and an --output prefix\n");
    exit(EXIT_FAILURE);
  }

  if (options.session_params.tile_size > 0) {
    options.session_params.use_auto_tile = true;
  }

  /* find matching device */
  const DeviceType device_type = Device::type_from_string(devicename.c_str());

  bool device_available = false;
  bool device_driver_outdated = false;
  for (const DeviceInfo &info : Device::available_devices(DEVICE_MASK(device_type))) {
    if (info.meets_driver_requirement) {
      options.session_params.device = info;
      device_available = true;
      break;
    }
    device_driver_outdated = true;
  }

  /* handle invalid configurations */
  if (options.session_params.device.type == DEVICE_NONE || !device_available) {
    if (device_driver_outdated) {
      fprintf(stderr, "Device driver outdated: %s\n", devicename.c_str());
    }
    else {
      fprintf(stderr, "Unknown device: %s\n", devicename.c_str());
    }
    exit(EXIT_FAILURE);
  }
#ifdef WITH_OSL
  else if (!(ssname == "osl" || ssname == "svm")) {
    fprintf(stderr, "Unknown shading system: %s\n", ssname.c_str());
    exit(EXIT_FAILURE);
  }
  else if (options.scene_params.shadingsystem == SHADINGSYSTEM_OSL &&
           options.session_params.device.type != DEVICE_CPU)
  {
    fprintf(stderr, "OSL shading system only works with CPU device\n");
    exit(EXIT_FAILURE);
  }
#endif
  else if (options.session_params.samples < 0) {
    fprintf(stderr, "Invalid number of samples: %d\n", options.session_params.samples);
    exit(EXIT_FAILURE);
  }
  else if (options.filepath.empty()) {
    fprintf(stderr, "No file path specified\n");
    exit(EXIT_FAILURE);
  }
  if (options.dlss) {
    if (!Denoiser::is_device_supported(DENOISER_DLSS, options.session_params.device)) {
      fprintf(stderr, "DLSS is unavailable on the selected device\n");
      exit(EXIT_FAILURE);
    }
    options.session_params.denoise_device = options.session_params.device;
  }
}

CCL_NAMESPACE_END

using namespace ccl;

int main(const int argc, const char **argv)
{
  log_init(nullptr);
  path_init();
  system_max_open_files_ensure();
  options_parse(argc, argv);

#ifdef WITH_CYCLES_STANDALONE_GUI
  if (options.session_params.background) {
#endif
    const double load_start = time_dt();
    session_init();
    if (!options.sequence_filepath.empty()) {
      printf("SCENE_LOAD %.6f\n", time_dt() - load_start);
      const bool success = render_sequence();
      session_exit();
      return success ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    options.session->wait();
    session_exit();
#ifdef WITH_CYCLES_STANDALONE_GUI
  }
  else {
    const string title = "photara_rs: " + path_filename(options.filepath);

    /* init/exit are callback so they run while GL is initialized */
    window_main_loop(title.c_str(),
                     options.width,
                     options.height,
                     session_init,
                     session_exit,
                     resize,
                     display,
                     keyboard,
                     motion);
  }
#endif

  return 0;
}
