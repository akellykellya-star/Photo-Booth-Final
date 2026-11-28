#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "photo_booth/AppConfig.hpp"
#include "photo_booth/ImageCapture.hpp"
#include "photo_booth/ImageProcessing.hpp"

namespace {

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------

const std::array<const char*, 4> kContrastNames{
    "stretch", "linear", "equalize", "match"};
const std::array<const char*, 4> kGeometryNames{
    "rotate", "affine", "perspective", "log-polar"};
const std::array<const char*, 3> kFrequencyShapeNames{
    "ideal", "Butterworth", "Gaussian"};
const std::array<const char*, 6> kSpatialNames{
    "box", "Gaussian", "median", "bilateral", "sharpen", "custom 3x3"};
const std::array<double, 5> kGeometryScales{0.5, 0.75, 1.0, 1.25, 1.5};

struct ClassifierState {
    std::vector<cv::Mat> samples; 
    std::vector<int> labels;       

    bool has_prediction{false};
    photo_booth::ClassificationResult minimum_distance;
    photo_booth::ClassificationResult cosine;
    std::string statistics_summary;
};

struct ProcessingState {
    // Enhancement
    bool contrast_enabled{true};
    int contrast_mode{0}; 
    double linear_low{20.0};
    double linear_high{235.0};
    cv::Mat histogram_reference;

    bool grayscale_enabled{false};
    bool inversion_enabled{false};
    bool quantization_enabled{false};
    bool igs_quantization_enabled{false};
    bool otsu_enabled{false};
    bool edge_enabled{false};
    int quantization_levels{8};

    // Spatial filtering
    bool blur_enabled{false};
    int blur_kernel_size{5};
    int spatial_mode{-1}; 
    cv::Mat custom_kernel;

     bool frequency_enabled{false};
    bool frequency_lowpass{true};
    int frequency_shape{0}; 
    double frequency_cutoff{35.0};
    int butterworth_order{2};
    bool rotation_enabled{false};
    int geometry_mode{0}; 
    double rotation_angle{0.0};
    std::size_t geometry_scale_index{2};

    photo_booth::CornerDetectionConfig corners;
    bool harris_enabled{false};
    bool fast_enabled{false};
    bool data_embedding_enabled{false};
    ClassifierState classifier;
};

ProcessingState makeInitialState(const photo_booth::AppConfig& config)
{
    ProcessingState state;
    state.corners = config.corner_detection;
    state.harris_enabled = config.corner_detection.enabled &&
                           config.corner_detection.method == "harris";
    state.fast_enabled = config.corner_detection.enabled &&
                         config.corner_detection.method == "fast";
    return state;
}

// ---------------------------------------------------------------------------
// Processing pipeline (one small function per stage)
// ---------------------------------------------------------------------------

cv::Mat applyContrast(const cv::Mat& frame, const ProcessingState& state)
{
    switch (state.contrast_mode) {
    case 1:
        return photo_booth::linearContrast(
            frame, state.linear_low, state.linear_high);
    case 2:
        return photo_booth::histogramEqualization(frame);
    case 3:
        if (!state.histogram_reference.empty()) {
            return photo_booth::histogramMatching(
                frame, state.histogram_reference);
        }
        break; 
    default:
        break;
    }
    return photo_booth::dynamicContrast(frame, 1, 99);
}

cv::Mat applySpatial(const cv::Mat& frame, const ProcessingState& state)
{
    if (state.spatial_mode >= 0 && state.spatial_mode <= 4) {
        return photo_booth::spatialFilter(
            frame, state.spatial_mode, state.blur_kernel_size);
    }
    if (state.spatial_mode == 5 && !state.custom_kernel.empty()) {
        return photo_booth::customSpatialFilter(frame, state.custom_kernel);
    }
    return frame;
}

cv::Mat applyFrequency(const cv::Mat& frame, const ProcessingState& state)
{
    const double maxCutoff = std::hypot(frame.cols, frame.rows) / 2.0;
    const double cutoff = std::min(state.frequency_cutoff, maxCutoff);
    return photo_booth::frequencyFilter(
        frame, state.frequency_lowpass, state.frequency_shape,
        cutoff, state.butterworth_order);
}

cv::Mat applyGeometry(const cv::Mat& frame, const ProcessingState& state)
{
    const double scale = kGeometryScales[state.geometry_scale_index];

    switch (state.geometry_mode) {
    case 1:
        return photo_booth::affineTransform(
            frame, state.rotation_angle, scale, 20.0, 0.0);

    case 2: {
        const float right = static_cast<float>(frame.cols - 1);
        const float bottom = static_cast<float>(frame.rows - 1);
        const float inset = static_cast<float>(
            0.1 * std::min(frame.cols, frame.rows) * scale);
        const std::vector<cv::Point2f> source{
            {0.0F, 0.0F}, {right, 0.0F}, {right, bottom}, {0.0F, bottom}};
        const std::vector<cv::Point2f> destination{
            {inset, inset}, {right - inset, 0.0F},
            {right, bottom - inset}, {0.0F, bottom}};
        return photo_booth::perspectiveTransform(frame, source, destination);
    }

    case 3:
        return photo_booth::logPolarTransform(frame);

    default:
        return photo_booth::rotateImage(frame, state.rotation_angle);
    }
}

cv::Mat applyCornerDetection(const cv::Mat& frame, const ProcessingState& state)
{
    cv::Mat mask;
    if (state.harris_enabled) {
        mask = photo_booth::detectHarrisCorners(
            frame,
            std::max(2, state.corners.harris_block_size),
            state.corners.harris_aperture_size,
            state.corners.harris_k,
            state.corners.harris_threshold_ratio);
    } else if (state.fast_enabled) {
        mask = photo_booth::detectFASTCorners(
            frame,
            state.corners.fast_threshold,
            state.corners.fast_nonmax_suppression);
    } else {
        return frame;
    }
    return photo_booth::drawCornerOverlay(frame, mask);
}

cv::Mat processFrame(
    const cv::Mat& frame,
    const photo_booth::ProcessingConfig& config,
    const ProcessingState& state)
{
    cv::Mat processed_frame = frame.clone();

    if (config.channel_swap_enabled) {
        processed_frame = photo_booth::swapRedBlueChannels(processed_frame);
    }
    if (state.contrast_enabled) {
        processed_frame = applyContrast(processed_frame, state);
    }
    if (state.grayscale_enabled) {
        processed_frame = photo_booth::grayscaleImage(processed_frame);
    }
    if (state.blur_enabled) {
        processed_frame = photo_booth::blurImage(
            processed_frame, state.blur_kernel_size);
    }
    processed_frame = applySpatial(processed_frame, state);
    if (state.frequency_enabled) {
        processed_frame = applyFrequency(processed_frame, state);
    }
    if (state.edge_enabled) {
        processed_frame = photo_booth::edgeDetectImage(
            processed_frame, 50.0, 150.0);
    }
    if (state.inversion_enabled) {
        processed_frame = photo_booth::invertImage(processed_frame);
    }
    if (state.quantization_enabled) {
        processed_frame = photo_booth::quantizeImage(
            processed_frame, state.quantization_levels);
    }
    if (state.igs_quantization_enabled) {
        processed_frame = photo_booth::igsQuantizeImage(
            processed_frame, state.quantization_levels);
    }
    if (state.otsu_enabled) {
        processed_frame = photo_booth::otsuThresholdImage(processed_frame);
    }
    if (state.rotation_enabled) {
        processed_frame = applyGeometry(processed_frame, state);
    }
    processed_frame = applyCornerDetection(processed_frame, state);
    if (state.data_embedding_enabled) {
        processed_frame = photo_booth::embedIconPhaseDispersion(processed_frame);
    }

    return processed_frame;
}

void updateClassifierPrediction(ProcessingState& state, const cv::Mat& processed)
{
    ClassifierState& classifier = state.classifier;

    std::vector<int> distinct = classifier.labels;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());

    classifier.has_prediction = distinct.size() >= 2;
    if (!classifier.has_prediction) {
        return;
    }

    const cv::Mat feature = photo_booth::imageFeatureVector(processed);
    classifier.minimum_distance = photo_booth::minimumDistanceClassifier(
        feature, classifier.samples, classifier.labels);
    classifier.cosine = photo_booth::cosineSimilarityClassifier(
        feature, classifier.samples, classifier.labels);
}

// ---------------------------------------------------------------------------
// On-screen display
// ---------------------------------------------------------------------------

const std::vector<std::string>& controlsHelp()
{
    static const std::vector<std::string> lines{
        "Contrast : C on/off | V mode | M capture match reference | l / L linear low / high",
        "Quantize : N uniform | A IGS | [ ] levels | W Otsu threshold",
        "Point ops: G grayscale | I invert | E Canny edges",
        "Geometry : R on/off | J mode (rotate/affine/perspective/log-polar) | , . angle | S scale",
        "Spatial  : B Gaussian blur | T preset (box/gauss/median/bilateral/sharpen)",
        "           6 custom 3x3 kernel (type 9 values in the terminal) | - + kernel size",
        "Frequency: Y on/off | U shape (ideal/Butterworth/Gaussian) | O low/high pass",
        "           7 8 cutoff | 5 Butterworth order",
        "Corners  : H Harris | F FAST | X off | 9 0 threshold (lower/raise)",
        "Embedding: D Fourier phase-dispersion icon (recovered icon shown top right)",
        "Classify : 1 2 3 add training sample for class | Z clear samples",
        "           K classify + leave-one-out statistics (terminal)",
        "Other    : SPACE capture (countdown) | P or ? help | Q / Esc quit",
    };
    return lines;
}

void printControls(std::ostream& out)
{
    out << "\nPhoto Booth controls\n--------------------\n";
    for (const std::string& line : controlsHelp()) {
        out << line << '\n';
    }
    out << '\n';
}

void drawText(
    cv::Mat& image,
    const std::string& text,
    int x,
    int y,
    double scale = 0.45,
    const cv::Scalar& color = cv::Scalar(255, 255, 255))
{
    cv::putText(
        image,
        text,
        cv::Point(x, y),
        cv::FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv::LINE_AA);
}

void drawPanel(cv::Mat& image, const cv::Rect& area, double alpha = 0.6)
{
    const cv::Rect clipped = area & cv::Rect(0, 0, image.cols, image.rows);
    if (clipped.empty()) {
        return;
    }
    cv::Mat region = image(clipped);
    const cv::Mat black(region.size(), region.type(), cv::Scalar::all(0));
    cv::addWeighted(black, alpha, region, 1.0 - alpha, 0.0, region);
}

const char* onOff(bool value)
{
    return value ? "ON" : "OFF";
}

std::string formatNumber(double value, int precision)
{
    std::ostringstream text;
    text << std::fixed << std::setprecision(precision) << value;
    return text.str();
}

std::vector<std::string> buildStatusLines(const ProcessingState& state)
{
    std::vector<std::string> lines;

    // Contrast
    std::string contrast = std::string("C Contrast ") + onOff(state.contrast_enabled) +
        " [" + kContrastNames[static_cast<std::size_t>(state.contrast_mode)];
    if (state.contrast_mode == 1) {
        contrast += " " + formatNumber(state.linear_low, 0) + "-" +
                    formatNumber(state.linear_high, 0);
    } else if (state.contrast_mode == 3 && state.histogram_reference.empty()) {
        contrast += " - press M to set reference";
    }
    contrast += "]   G Gray " + std::string(onOff(state.grayscale_enabled)) +
                "   I Invert " + onOff(state.inversion_enabled) +
                "   E Edges " + onOff(state.edge_enabled);
    lines.push_back(contrast);

    // Quantization
    lines.push_back(
        std::string("N Quant ") + onOff(state.quantization_enabled) +
        "   A IGS " + onOff(state.igs_quantization_enabled) +
        "   levels " + std::to_string(state.quantization_levels) +
        "   W Otsu " + onOff(state.otsu_enabled));

    // Spatial
    std::string spatial = std::string("B Blur ") + onOff(state.blur_enabled) +
        "   T Spatial [";
    spatial += state.spatial_mode < 0
        ? "off"
        : kSpatialNames[static_cast<std::size_t>(state.spatial_mode)];
    spatial += "]   kernel " + std::to_string(state.blur_kernel_size);
    lines.push_back(spatial);

    // Frequency
    std::string frequency = std::string("Y Freq ") + onOff(state.frequency_enabled) +
        " [" + kFrequencyShapeNames[static_cast<std::size_t>(state.frequency_shape)] +
        (state.frequency_lowpass ? " low-pass" : " high-pass") +
        " D0=" + formatNumber(state.frequency_cutoff, 0);
    if (state.frequency_shape == 1) {
        frequency += " n=" + std::to_string(state.butterworth_order);
    }
    frequency += "]";
    lines.push_back(frequency);

    // Geometry
    lines.push_back(
        std::string("R Geometry ") + onOff(state.rotation_enabled) + " [" +
        kGeometryNames[static_cast<std::size_t>(state.geometry_mode)] +
        "]   angle " + formatNumber(state.rotation_angle, 0) +
        "   scale " + formatNumber(kGeometryScales[state.geometry_scale_index], 2));

    // Corners and embedding
    lines.push_back(
        std::string("H Harris ") + onOff(state.harris_enabled) +
        " (thr " + formatNumber(state.corners.harris_threshold_ratio, 4) + ")" +
        "   F FAST " + onOff(state.fast_enabled) +
        " (thr " + std::to_string(state.corners.fast_threshold) + ")" +
        "   D Embed " + onOff(state.data_embedding_enabled));

    // Classification
    std::array<int, 3> counts{0, 0, 0};
    for (const int label : state.classifier.labels) {
        if (label >= 1 && label <= 3) {
            ++counts[static_cast<std::size_t>(label - 1)];
        }
    }
    std::string classify = "Samples c1=" + std::to_string(counts[0]) +
        " c2=" + std::to_string(counts[1]) + " c3=" + std::to_string(counts[2]);
    if (state.classifier.has_prediction) {
        classify += "   MinDist: class " +
            std::to_string(state.classifier.minimum_distance.label) +
            "   Cosine: class " + std::to_string(state.classifier.cosine.label);
    } else {
        classify += "   (1/2/3 add samples; need two classes)";
    }
    if (!state.classifier.statistics_summary.empty()) {
        classify += "   " + state.classifier.statistics_summary;
    }
    lines.push_back(classify);

    return lines;
}

cv::Mat orientForDisplay(const cv::Mat& image, const photo_booth::PreviewConfig& config)
{
    cv::Mat oriented = image.clone();

    switch (config.rotation) {
    case 90:
        cv::rotate(oriented, oriented, cv::ROTATE_90_CLOCKWISE);
        break;
    case 180:
        cv::rotate(oriented, oriented, cv::ROTATE_180);
        break;
    case 270:
        cv::rotate(oriented, oriented, cv::ROTATE_90_COUNTERCLOCKWISE);
        break;
    default:
        break;
    }

    if (config.mirror) {
        cv::flip(oriented, oriented, 1);
    }
    return oriented;
}

void drawEmbeddedIconThumbnail(cv::Mat& preview_frame, const cv::Mat& processed_frame)
{
    if (preview_frame.cols < 120 || preview_frame.rows < 80) {
        return;
    }
    try {
        const cv::Mat recovered_icon =
            photo_booth::extractEmbeddedIcon(processed_frame);
        cv::Mat enlarged_icon;
        cv::resize(recovered_icon, enlarged_icon, cv::Size(48, 48), 0.0, 0.0,
                   cv::INTER_NEAREST);
        cv::Mat icon_bgr;
        cv::cvtColor(enlarged_icon, icon_bgr, cv::COLOR_GRAY2BGR);
        const cv::Rect icon_area(preview_frame.cols - 58, 24, 48, 48);
        icon_bgr.copyTo(preview_frame(icon_area));
        drawText(preview_frame, "recovered", preview_frame.cols - 78, 16, 0.38);
    } catch (const std::exception&) {
    }
}

void showPreviewFrame(
    const cv::Mat& frame,
    const photo_booth::PreviewConfig& config,
    const ProcessingState& state,
    bool show_help,
    const std::string& message = {})
{
    cv::Mat preview_frame = orientForDisplay(frame, config);

    const std::vector<std::string> status_lines = buildStatusLines(state);
    constexpr int kLineHeight = 22;
    const int panel_height = 40 + static_cast<int>(status_lines.size()) * kLineHeight;
    drawPanel(preview_frame, cv::Rect(0, 0, preview_frame.cols, panel_height));

    drawText(preview_frame, "PHOTO BOOTH", 10, 25, 0.65);
    drawText(preview_frame, "P = help   SPACE = capture   Q = quit",
             200, 25, 0.45, cv::Scalar(200, 255, 200));

    int y = 52;
    for (const std::string& line : status_lines) {
        drawText(preview_frame, line, 10, y);
        y += kLineHeight;
    }

    if (state.data_embedding_enabled) {
        drawEmbeddedIconThumbnail(preview_frame, frame);
    }

    if (show_help) {
        const std::vector<std::string>& help = controlsHelp();
        const int top = panel_height + 8;
        const int height = 40 + static_cast<int>(help.size()) * kLineHeight;
        drawPanel(preview_frame,
                  cv::Rect(0, top, preview_frame.cols, height), 0.75);
        drawText(preview_frame, "CONTROLS (press P to close)", 10, top + 24, 0.55,
                 cv::Scalar(120, 255, 255));
        int help_y = top + 50;
        for (const std::string& line : help) {
            drawText(preview_frame, line, 10, help_y, 0.42);
            help_y += kLineHeight;
        }
    }

    if (!message.empty()) {
        drawText(preview_frame, message, 10, preview_frame.rows - 20, 0.55,
                 cv::Scalar(80, 80, 255));
    }

    cv::imshow(config.window_name, preview_frame);
}

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------

std::filesystem::path nextCaptureFilename(
    const std::string& configured_filename)
{
    std::filesystem::path configured{
        configured_filename};

    std::filesystem::path directory =
        configured.parent_path();

    if (!directory.empty()) {
        std::filesystem::create_directories(
            directory);
    }

    const std::string stem =
        configured.stem().string().empty()
            ? "captured_image"
            : configured.stem().string();

    std::string extension =
        configured.extension().string();

    if (extension.empty()) {
        extension = ".png";
    }

    for (int index = 1; index <= 9999; ++index) {
        std::ostringstream filename;
        filename
            << stem
            << "_"
            << std::setfill('0')
            << std::setw(3)
            << index
            << extension;

        const auto candidate =
            directory / filename.str();

        if (!std::filesystem::exists(candidate)) {
            return candidate;
        }
    }

    throw std::runtime_error(
        "Unable to find an available capture filename.");
}

bool captureWithCountdown(
    const cv::Mat& processed_frame,
    const photo_booth::PreviewConfig& preview_config,
    const photo_booth::CaptureConfig& capture_config)
{
    if (processed_frame.empty()) {
        std::cerr
            << "Unable to capture: processed frame is empty.\n";
        return true;
    }

    const cv::Mat capture_frame =
        processed_frame.clone();

    for (int count = 3; count >= 1; --count) {
        cv::Mat countdown_frame =
            orientForDisplay(capture_frame, preview_config);

        drawText(
            countdown_frame,
            std::to_string(count),
            std::max(20, countdown_frame.cols / 2 - 20),
            std::max(60, countdown_frame.rows / 2),
            2.0);

        cv::imshow(
            preview_config.window_name,
            countdown_frame);

        cv::waitKey(1000);
    }

    const auto output_path =
        nextCaptureFilename(
            capture_config.output_filename);

    if (!cv::imwrite(
            output_path.string(),
            capture_frame)) {
        std::cerr
            << "Unable to save image to "
            << output_path.string()
            << '\n';

        return true;
    }

    std::cout
        << "Captured image: "
        << output_path.string()
        << '\n';

    return true;
}

// ---------------------------------------------------------------------------
// Keyboard handling (grouped by capability)
// ---------------------------------------------------------------------------

void toggle(bool& flag, const char* name)
{
    flag = !flag;
    std::cout << name << ": " << onOff(flag) << '\n';
}

bool readCustomKernel(ProcessingState& state)
{
    cv::Mat kernel(3, 3, CV_32F);
    std::cout << "Enter nine custom 3x3 kernel values, row by row: ";
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            std::cin >> kernel.at<float>(row, column);
        }
    }
    if (!std::cin) {
        std::cin.clear();
        std::cin.ignore(10000, '\n');
        std::cout << "Invalid kernel input; custom filter unchanged.\n";
        return false;
    }
    state.custom_kernel = kernel;
    state.spatial_mode = 5;
    std::cout << "Custom 3x3 spatial kernel enabled.\n";
    return true;
}

bool handleEnhancementKey(int key, ProcessingState& state, const cv::Mat& processed_frame)
{
    switch (key) {
    case 'c': case 'C':
        toggle(state.contrast_enabled, "Contrast enhancement");
        return true;

    case 'v': case 'V':
        state.contrast_mode = (state.contrast_mode + 1) % 4;
        std::cout << "Contrast mode: "
                  << kContrastNames[static_cast<std::size_t>(state.contrast_mode)] << '\n';
        if (state.contrast_mode == 3 && state.histogram_reference.empty()) {
            std::cout << "  No reference yet: press M to capture one "
                         "(falling back to percentile stretch).\n";
        }
        return true;

    case 'm': case 'M':
        state.histogram_reference = processed_frame.clone();
        state.contrast_mode = 3;
        std::cout << "Histogram reference captured; contrast matching enabled.\n";
        return true;

    case 'l':  // raise the linear-stretch input low point (wraps 0..60)
        state.linear_low = state.linear_low >= 60.0 ? 0.0 : state.linear_low + 10.0;
        state.contrast_mode = 1;
        std::cout << "Linear contrast input range: " << state.linear_low
                  << " - " << state.linear_high << '\n';
        return true;

    case 'L':
        state.linear_high = state.linear_high <= 200.0 ? 255.0 : state.linear_high - 5.0;
        state.contrast_mode = 1;
        std::cout << "Linear contrast input range: " << state.linear_low
                  << " - " << state.linear_high << '\n';
        return true;

    case 'g': case 'G': toggle(state.grayscale_enabled, "Grayscale"); return true;
    case 'i': case 'I': toggle(state.inversion_enabled, "Image inversion"); return true;
    case 'e': case 'E': toggle(state.edge_enabled, "Edge detection"); return true;
    case 'w': case 'W': toggle(state.otsu_enabled, "Otsu thresholding"); return true;

    case 'n': case 'N':
        toggle(state.quantization_enabled, "Uniform quantization");
        std::cout << "  levels: " << state.quantization_levels << '\n';
        return true;

    case 'a': case 'A':
        toggle(state.igs_quantization_enabled, "IGS quantization");
        std::cout << "  levels: " << state.quantization_levels << '\n';
        return true;

    case ']':
        state.quantization_levels = std::min(256, state.quantization_levels * 2);
        std::cout << "Quantization levels: " << state.quantization_levels << '\n';
        return true;

    case '[':
        state.quantization_levels = std::max(2, state.quantization_levels / 2);
        std::cout << "Quantization levels: " << state.quantization_levels << '\n';
        return true;

    default:
        return false;
    }
}

bool handleFilterKey(int key, ProcessingState& state)
{
    switch (key) {
    case 'r': case 'R':
        toggle(state.rotation_enabled, "Geometric transformation");
        return true;

    case 'j': case 'J':
        state.geometry_mode = (state.geometry_mode + 1) % 4;
        std::cout << "Geometry mode: "
                  << kGeometryNames[static_cast<std::size_t>(state.geometry_mode)] << '\n';
        return true;

    case ',':
        state.rotation_angle = std::max(-180.0, state.rotation_angle - 5.0);
        std::cout << "Rotation angle: " << state.rotation_angle << " degrees\n";
        return true;

    case '.':
        state.rotation_angle = std::min(180.0, state.rotation_angle + 5.0);
        std::cout << "Rotation angle: " << state.rotation_angle << " degrees\n";
        return true;

    case 's': case 'S':
        state.geometry_scale_index =
            (state.geometry_scale_index + 1) % kGeometryScales.size();
        std::cout << "Geometry scale/strength: "
                  << kGeometryScales[state.geometry_scale_index]
                  << " (affine scale, perspective strength)\n";
        return true;

    case 'b': case 'B':
        toggle(state.blur_enabled, "Gaussian blur");
        std::cout << "  kernel: " << state.blur_kernel_size << "x"
                  << state.blur_kernel_size << '\n';
        return true;

    case '-': case '_':
        state.blur_kernel_size = std::max(3, state.blur_kernel_size - 2);
        std::cout << "Kernel size: " << state.blur_kernel_size << '\n';
        return true;

    case '+': case '=':
        state.blur_kernel_size = std::min(31, state.blur_kernel_size + 2);
        std::cout << "Kernel size: " << state.blur_kernel_size << '\n';
        return true;

    case 't': case 'T':
        // off -> box -> Gaussian -> median -> bilateral -> sharpen -> off
        state.spatial_mode = state.spatial_mode >= 4 ? -1 : state.spatial_mode + 1;
        std::cout << "Spatial filter: "
                  << (state.spatial_mode < 0
                          ? "off"
                          : kSpatialNames[static_cast<std::size_t>(state.spatial_mode)])
                  << '\n';
        return true;

    case '6':
        readCustomKernel(state);
        return true;

    case 'y': case 'Y':
        toggle(state.frequency_enabled, "Frequency filter");
        return true;

    case 'u': case 'U':
        state.frequency_shape = (state.frequency_shape + 1) % 3;
        std::cout << "Frequency shape: "
                  << kFrequencyShapeNames[static_cast<std::size_t>(state.frequency_shape)]
                  << '\n';
        return true;

    case 'o': case 'O':
        state.frequency_lowpass = !state.frequency_lowpass;
        std::cout << "Frequency type: "
                  << (state.frequency_lowpass ? "low-pass" : "high-pass") << '\n';
        return true;

    case '7':
        state.frequency_cutoff = std::max(5.0, state.frequency_cutoff - 5.0);
        std::cout << "Frequency cutoff D0: " << state.frequency_cutoff << '\n';
        return true;

    case '8':
        state.frequency_cutoff = std::min(300.0, state.frequency_cutoff + 5.0);
        std::cout << "Frequency cutoff D0: " << state.frequency_cutoff << '\n';
        return true;

    case '5':
        state.butterworth_order = state.butterworth_order % 4 + 1;
        std::cout << "Butterworth order: " << state.butterworth_order << '\n';
        return true;

    default:
        return false;
    }
}

bool handleFeatureKey(int key, ProcessingState& state)
{
    switch (key) {
    case 'h': case 'H':
        toggle(state.harris_enabled, "Harris corner detection");
        state.fast_enabled = false;
        return true;

    case 'f': case 'F':
        toggle(state.fast_enabled, "FAST corner detection");
        state.harris_enabled = false;
        return true;

    case 'x': case 'X':
        state.harris_enabled = false;
        state.fast_enabled = false;
        std::cout << "Corner detection: OFF\n";
        return true;

    case '9': 
        state.corners.harris_threshold_ratio =
            std::max(0.0005, state.corners.harris_threshold_ratio / 1.5);
        state.corners.fast_threshold = std::max(5, state.corners.fast_threshold - 5);
        std::cout << "Corner thresholds: Harris "
                  << state.corners.harris_threshold_ratio << ", FAST "
                  << state.corners.fast_threshold << '\n';
        return true;

    case '0': 
        state.corners.harris_threshold_ratio =
            std::min(0.5, state.corners.harris_threshold_ratio * 1.5);
        state.corners.fast_threshold = std::min(100, state.corners.fast_threshold + 5);
        std::cout << "Corner thresholds: Harris "
                  << state.corners.harris_threshold_ratio << ", FAST "
                  << state.corners.fast_threshold << '\n';
        return true;

    case 'd': case 'D':
        toggle(state.data_embedding_enabled, "Fourier phase icon embedding");
        return true;

    default:
        return false;
    }
}

bool handleClassifierKey(int key, ProcessingState& state, const cv::Mat& processed_frame)
{
    ClassifierState& classifier = state.classifier;

    switch (key) {
    case '1': case '2': case '3': {
        const int label = key - '0';
        classifier.samples.push_back(
            photo_booth::imageFeatureVector(processed_frame));
        classifier.labels.push_back(label);
        classifier.statistics_summary.clear();
        const auto count = std::count(
            classifier.labels.begin(), classifier.labels.end(), label);
        std::cout << "Saved class " << label << " training sample (class has "
                  << count << ").\n";
        return true;
    }

    case 'z': case 'Z':
        classifier.samples.clear();
        classifier.labels.clear();
        classifier.has_prediction = false;
        classifier.statistics_summary.clear();
        std::cout << "Training samples cleared.\n";
        return true;

    case 'k': case 'K': {
        std::vector<int> distinct = classifier.labels;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        if (distinct.size() < 2) {
            std::cout << "Add training samples for at least two classes "
                         "(keys 1, 2, 3) first.\n";
            return true;
        }

        const cv::Mat feature = photo_booth::imageFeatureVector(processed_frame);
        const auto minimum = photo_booth::minimumDistanceClassifier(
            feature, classifier.samples, classifier.labels);
        const auto cosine = photo_booth::cosineSimilarityClassifier(
            feature, classifier.samples, classifier.labels);
        std::cout << "\nCurrent frame -> minimum-distance class " << minimum.label
                  << " (distance " << minimum.score << "), cosine class "
                  << cosine.label << " (similarity " << cosine.score << ")\n";

        const auto minimumStats = photo_booth::evaluateClassifier(
            classifier.samples, classifier.labels, false);
        const auto cosineStats = photo_booth::evaluateClassifier(
            classifier.samples, classifier.labels, true);
        std::cout << photo_booth::formatClassificationStatistics(
                         minimumStats, "Minimum distance to mean")
                  << photo_booth::formatClassificationStatistics(
                         cosineStats, "Cosine similarity");

        if (minimumStats.tested > 0) {
            classifier.statistics_summary =
                "LOO acc: MinDist " + formatNumber(minimumStats.accuracy, 1) +
                "%  Cosine " + formatNumber(cosineStats.accuracy, 1) + "%";
        } else {
            classifier.statistics_summary = "LOO acc: need 2+ samples per class";
        }
        return true;
    }

    default:
        return false;
    }
}

bool handleKey(
    const int key,
    ProcessingState& state,
    bool& show_help,
    const cv::Mat& processed_frame,
    const photo_booth::PreviewConfig& preview_config,
    const photo_booth::CaptureConfig& capture_config)
{
    if (key < 0) {
        return true;
    }

    switch (key) {
    case 27:
    case 'q':
    case 'Q':
        return false;

    case 'p': case 'P': case '?': case '/':
        show_help = !show_help;
        return true;

    case ' ':
        return captureWithCountdown(
            processed_frame, preview_config, capture_config);

    default:
        break;
    }

    if (handleEnhancementKey(key, state, processed_frame) ||
        handleFilterKey(key, state) ||
        handleFeatureKey(key, state) ||
        handleClassifierKey(key, state, processed_frame)) {
        return true;
    }

    return true;  // unknown key: ignore
}

}  // namespace

int main(
    int argc,
    char* argv[])
{
    try {
        std::filesystem::path config_path{
            "config.toml"};

        if (argc > 2) {
            std::cerr
                << "Usage: "
                << argv[0]
                << " [config.toml]\n";
            return EXIT_FAILURE;
        }

        if (argc == 2) {
            const std::string argument{
                argv[1]};

            if (argument == "-h" ||
                argument == "--help") {
                std::cout
                    << "Usage: "
                    << argv[0]
                    << " [config.toml]\n\n"
                    << "Runs the photo-booth image-processing "
                    << "application.\n";
                printControls(std::cout);
                return EXIT_SUCCESS;
            }

            config_path = argument;
        }

        const auto config =
            photo_booth::loadConfig(
                config_path);

        photo_booth::ImageCapture camera(
            photo_booth::makeImageCaptureConfiguration(
                config.camera));

        if (!camera.open()) {
            std::cerr
                << camera.errorMessage()
                << '\n';
            return EXIT_FAILURE;
        }

        std::cout
            << camera
            << '\n';
        printControls(std::cout);

        cv::namedWindow(
            config.preview.window_name,
            cv::WINDOW_AUTOSIZE);

        ProcessingState processing_state = makeInitialState(config);
        bool show_help = false;
        std::string last_error;

        while (true) {
            if (!camera.read()) {
                std::cerr
                    << camera.errorMessage()
                    << '\n';
                return EXIT_FAILURE;
            }

            cv::Mat processed_frame;
            std::string error;
            try {
                processed_frame = processFrame(
                    camera.image(),
                    config.processing,
                    processing_state);
                updateClassifierPrediction(processing_state, processed_frame);
            } catch (const std::exception& failure) {
                error = failure.what();
                processed_frame = camera.image().clone();
            }

            if (error != last_error) {
                if (!error.empty()) {
                    std::cerr << "Processing error: " << error << '\n';
                }
                last_error = error;
            }

            showPreviewFrame(
                processed_frame,
                config.preview,
                processing_state,
                show_help,
                error.empty() ? std::string{} : "ERROR: " + error.substr(0, 100));

            int key = cv::waitKey(1);
            if (key >= 0) {
                key &= 0xFF;  // some backends set high bits
            }

            if (!handleKey(
                    key,
                    processing_state,
                    show_help,
                    processed_frame,
                    config.preview,
                    config.capture)) {
                break;
            }
        }

        cv::destroyAllWindows();
    }
    catch (const cv::Exception& error) {
        std::cerr
            << "OpenCV error: "
            << error.what()
            << '\n';
        return EXIT_FAILURE;
    }
    catch (const std::exception& error) {
        std::cerr
            << "Error: "
            << error.what()
            << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
