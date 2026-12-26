// CPU-only interface to the encoder's input probe and libaji's configuration
// parser. The Python wizard uses the backend's presets directly.
#include "aji_conf.h"
extern "C" {
#include "encode_input.h"
}

#include <charconv>
#include <climits>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {

int probe(const char *path)
{
    AVFormatContext *fmt = nullptr;
    const AVCodec *codec = nullptr;
    int index = -1;
    if (avformat_open_input(&fmt, path, nullptr, nullptr) >= 0 &&
        avformat_find_stream_info(fmt, nullptr) >= 0)
        index = encode_video_stream(fmt, &codec);
    if (index < 0) {
        avformat_close_input(&fmt);
        throw std::runtime_error("cannot open input video");
    }
    AVStream *stream = fmt->streams[index];
    const AVRational fps = encode_frame_rate(fmt, stream);
    const auto *par = stream->codecpar;
    // Whitespace-delimited numeric fields, followed by codec name and duration.
    std::cout << index << ' ' << par->width << ' ' << par->height << ' '
              << fps.num << '/' << fps.den << ' ' << stream->time_base.den << ' '
              << codec->name << ' ' << (fmt->duration == AV_NOPTS_VALUE
                    ? -1.0 : double(fmt->duration) / AV_TIME_BASE) << '\n';
    avformat_close_input(&fmt);
    return 0;
}

// Enumerate standard and variant codes in numeric version order. Only show
// names the backend can select. Some selectors map to the same basename.
void rife_models(const char *dir)
{
    std::set<std::string> names;
    if (!std::filesystem::is_directory(dir)) return;
    for (const auto &entry : std::filesystem::directory_iterator(dir))
        if (entry.is_regular_file() && entry.path().extension() == ".onnx")
            names.insert(entry.path().stem().string());
    auto show = [&](int code) {
        for (bool ensemble : {false, true}) {
            const auto name = aji_rife_model_name(code, ensemble);
            if (!name.empty() && names.erase(name))
                std::cout << code << ' ' << ensemble << ' ' << name << '\n';
        }
    };
    for (int code = 10; code <= 999 && !names.empty(); ++code) {
        show(code);
        if (code >= 100) {
            show(code * 10 + 1);
            show(code * 10 + 2);
        }
    }
}

void write_section(const AjiConfSource::Section &section)
{
    for (const auto &[key, value] : section)
        std::cout << key << '=' << value << '\n';
}

void snapshot(const AjiConf &conf, const AjiConfSource &source, int slot)
{
    std::cout << "[global]\n";
    write_section(source.global);
    if (slot == 0) return;  // custom model or RIFE-only task
    const auto it = conf.slots.find(slot);
    if (it == conf.slots.end() || it->second.chains.empty())
        throw std::runtime_error("missing or empty slot");
    std::cout << "[slot_" << slot << "]\n";
    const auto raw = source.slots.find(slot);
    if (raw != source.slots.end()) {
        write_section(raw->second);
        return;
    }

    // Only these three built-ins appear in the wizard. They are plain model
    // chains, with the HD variant already chosen by apply_sharp_presets.
    if (slot < 1001 || slot > 1003)
        throw std::runtime_error("unsupported built-in slot");
    std::cout << "profile_name=" << it->second.profile_name << '\n'
              << std::setprecision(17);
    for (const auto &ch : it->second.chains) {
        const auto prefix = "chain_" + std::to_string(ch.index) + "_";
        std::cout << prefix << "min_resolution=" << ch.min_resolution << '\n'
                  << prefix << "max_resolution=" << ch.max_resolution << '\n'
                  << prefix << "min_fps=" << ch.min_fps << '\n'
                  << prefix << "max_fps=" << ch.max_fps << '\n';
        int step = 0;
        for (const auto &model : ch.models)
            std::cout << prefix << "model_" << ++step << "_name=" << model.name << '\n';
    }
}

void need_model(const std::string &dir, const std::string &name)
{
    const auto path = std::filesystem::u8path(dir) / std::filesystem::u8path(name + ".onnx");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || !std::filesystem::file_size(path, ec) || ec)
        throw std::runtime_error("missing or empty model: " + path.string());
}

void check(const AjiConf &conf, int slot, const char *models, const char *rife, const char *info)
{
    int index, w, h, num, den, tb_den;
    char slash;
    std::istringstream input(info);
    if (!(input >> index >> w >> h >> num >> slash >> den >> tb_den) ||
        index < 0 || w <= 0 || h <= 0 || w == INT_MAX || h == INT_MAX ||
        slash != '/' || num <= 0 || den <= 0 || tb_den <= 0)
        throw std::runtime_error("invalid video stream information");

    std::vector<std::string> skipped;
    const auto *ch = aji_select_chain(conf, slot, models, encode_even_size(w),
                                     encode_even_size(h), double(num) / den, &skipped);
    for (const auto &reason : skipped) std::cerr << reason << '\n';
    if (!ch)
        throw std::runtime_error("no matching chain");
    if (ch->invalid_rife_factor())
        throw std::runtime_error("invalid RIFE factor (must be at least 1 with a positive denominator)");

    bool upscale = false;
    for (const auto &model : ch->models) {
        if (!model.name.empty()) need_model(models, model.name);
        upscale |= !model.name.empty() || model.resize_factor_before_upscale != 100 ||
                   model.resize_height_before_upscale != 0;
    }
    std::string name = "-";
    if (ch->rife_enabled()) {
        int n = ch->rife_factor_num / std::gcd(ch->rife_factor_num, ch->rife_factor_den);
        if (n > INT_MAX / tb_den) throw std::runtime_error("RIFE factor too large for time base");
        name = aji_rife_model_name(ch->rife_model, ch->rife_ensemble);
        if (name.empty()) throw std::runtime_error("unsupported RIFE selector");
        need_model(rife, name);
    } else if (!upscale) {
        throw std::runtime_error("no active model, resize or interpolation");
    }
    std::cout << ch->index << ' ' << upscale << ' ' << name << ' '
              << ch->rife_factor_num << ' ' << ch->rife_factor_den << '\n';
}
} // namespace

int main(int argc, char **argv)
{
    try {
        const std::string action = argc > 1 ? argv[1] : "";
        if (action == "probe" && argc == 3) return probe(argv[2]);
        if (action == "rife-models" && argc == 3) {
            rife_models(argv[2]);
            return 0;
        }
        if (!((action == "models" && argc == 3) || (action == "snapshot" && argc == 4) ||
              (action == "check" && argc == 7)))
            throw std::runtime_error("expected probe INPUT, rife-models DIR, models CONF, snapshot CONF SLOT "
                                     "or check CONF SLOT MODELS RIFE PROBE");
        AjiConf conf;
        AjiConfSource source;
        std::string error;
        if (!aji_conf_load(argv[2], &conf, &error, &source))
            throw std::runtime_error(error + ": " + argv[2]);
        if (action == "models") {
            for (const auto &[id, slot] : conf.slots)
                for (const auto &ch : slot.chains)
                    for (const auto &model : ch.models)
                        if (!model.name.empty()) std::cout << model.name << '\n';
            return 0;
        }
        int slot = 0;
        const std::string id = argv[3];
        const auto parsed = std::from_chars(id.data(), id.data() + id.size(), slot);
        if (parsed.ec != std::errc() || parsed.ptr != id.data() + id.size() || slot < 0)
            throw std::runtime_error("invalid slot number");
        if (action == "snapshot")
            snapshot(conf, source, slot);
        else
            check(conf, slot, argv[4], argv[5], argv[6]);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "aji_profile: " << e.what() << '\n';
        return 1;
    }
}
