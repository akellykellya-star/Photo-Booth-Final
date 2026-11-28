#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace photo_booth {

// ---------------------------------------------------------------------------
// Basic point operations
// ---------------------------------------------------------------------------
cv::Mat swapRedBlueChannels(const cv::Mat& image);
cv::Mat invertImage(const cv::Mat& image);
cv::Mat quantizeImage(const cv::Mat& image, int levels);
cv::Mat igsQuantizeImage(const cv::Mat& image, int levels = 16);
cv::Mat otsuThresholdImage(const cv::Mat& image);
cv::Mat grayscaleImage(const cv::Mat& image);
cv::Mat blurImage(const cv::Mat& image, int kernel_size);
cv::Mat edgeDetectImage(const cv::Mat& image, double threshold1, double threshold2);

// ---------------------------------------------------------------------------
// Contrast / histogram processing
// ---------------------------------------------------------------------------
cv::Mat dynamicContrast(const cv::Mat& image, int low_percentile, int high_percentile);
cv::Mat linearContrast(const cv::Mat& image, double inputLow, double inputHigh);
cv::Mat histogramEqualization(const cv::Mat& image);
cv::Mat histogramMatching(const cv::Mat& image, const cv::Mat& reference);

// ---------------------------------------------------------------------------
// Geometric transformations
// ---------------------------------------------------------------------------
cv::Mat rotateImage(const cv::Mat& image, double angle);
cv::Mat affineTransform(const cv::Mat& image, double angleDegrees,
                        double scale, double translateX, double translateY);
cv::Mat perspectiveTransform(const cv::Mat& image,
                             const std::vector<cv::Point2f>& sourcePoints,
                             const std::vector<cv::Point2f>& destinationPoints);
// Log-polar remap. maxRadius <= 0 selects half of the image diagonal.
cv::Mat logPolarTransform(const cv::Mat& image, double maxRadius = 0.0);

// ---------------------------------------------------------------------------
// Spatial and frequency-domain filtering
// ---------------------------------------------------------------------------
// preset: 0 box, 1 Gaussian, 2 median, 3 bilateral, 4 sharpen
cv::Mat spatialFilter(const cv::Mat& image, int preset, int kernelSize);
cv::Mat customSpatialFilter(const cv::Mat& image, const cv::Mat& kernel);

// shape: 0 ideal, 1 Butterworth, 2 Gaussian. Output is grayscale (as BGR).
cv::Mat frequencyFilter(const cv::Mat& image, bool lowPass, int shape,
                        double cutoff, int butterworthOrder = 2);

// ---------------------------------------------------------------------------
// Corner detection
// ---------------------------------------------------------------------------

cv::Mat detectHarrisCorners(
    const cv::Mat& image,
    int blockSize = 2,
    int apertureSize = 3,
    double k = 0.04,
    double thresholdRatio = 0.01);

cv::Mat detectFASTCorners(
    const cv::Mat& image,
    int threshold = 20,
    bool nonmaxSuppression = true);

cv::Mat drawCornerOverlay(
    const cv::Mat& image,
    const cv::Mat& cornerMask);

// ---------------------------------------------------------------------------
// Data embedding by Fourier phase dispersion
// ---------------------------------------------------------------------------

cv::Mat embedPhaseDispersion(const cv::Mat& image, const cv::Mat& payload,
                             double phaseOffset = 0.65,
                             double minimumMagnitude = 150000.0);
cv::Mat extractPhaseDispersion(const cv::Mat& image, cv::Size payloadSize);

cv::Mat embedIconPhaseDispersion(const cv::Mat& image);
cv::Mat extractEmbeddedIcon(const cv::Mat& image);

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------
cv::Mat imageFeatureVector(const cv::Mat& image);

struct ClassificationResult {
    int label{-1};
    double score{0.0};
};

ClassificationResult minimumDistanceClassifier(
    const cv::Mat& feature, const std::vector<cv::Mat>& classSamples,
    const std::vector<int>& labels);
ClassificationResult cosineSimilarityClassifier(
    const cv::Mat& feature, const std::vector<cv::Mat>& classSamples,
    const std::vector<int>& labels);

struct ClassificationStatistics {
    std::vector<int> labels;          
    cv::Mat confusion;             
    int tested{0};                   
    int skipped{0};                 
    double accuracy{-1.0};           
    std::vector<double> precision;   
    std::vector<double> recall;       
};

ClassificationStatistics evaluateClassifier(
    const std::vector<cv::Mat>& samples,
    const std::vector<int>& labels,
    bool useCosineSimilarity);

std::string formatClassificationStatistics(
    const ClassificationStatistics& statistics,
    const std::string& classifierName);

double classificationAccuracy(
    const std::vector<cv::Mat>& samples,
    const std::vector<int>& labels,
    bool useCosineSimilarity);

}  // namespace photo_booth
