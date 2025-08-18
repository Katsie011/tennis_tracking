#ifndef COURT_DETECTION_H
#define COURT_DETECTION_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <cmath>

// Court corner points structure
struct CourtCorners
{
    cv::Point2f topLeft;
    cv::Point2f topRight;
    cv::Point2f bottomLeft;
    cv::Point2f bottomRight;

    CourtCorners() = default;
    CourtCorners(cv::Point2f tl, cv::Point2f tr, cv::Point2f bl, cv::Point2f br)
        : topLeft(tl), topRight(tr), bottomLeft(bl), bottomRight(br) {}
};

// Line structure for court detection
struct Line
{
    cv::Point2f start;
    cv::Point2f end;

    Line() = default;
    Line(cv::Point2f s, cv::Point2f e) : start(s), end(e) {}

    // Normalize line direction (start.x <= end.x, start.y <= end.y)
    void normalize()
    {
        if (start.x > end.x)
            std::swap(start.x, end.x);
        if (start.y > end.y)
            std::swap(start.y, end.y);
    }

    // Calculate the length of the line
    float length() const
    {
        return std::sqrt(std::pow((end.x - start.x), 2) +
                         std::pow((end.y - start.y), 2));
    }
};

class CourtDetector
{
public:
    CourtDetector(int width, int height);
    ~CourtDetector() = default;

    // Main court detection method
    CourtCorners detectCourt(const cv::Mat &frame);

    // Get the transformation matrix for court mapping
    cv::Mat getTransformationMatrix() const { return transformation_matrix; }

    // Get the processed frame with court overlay
    cv::Mat getProcessedFrame() const { return processed_frame; }

    // Set detection parameters
    void setCannyThresholds(int low, int high)
    {
        canny_low = low;
        canny_high = high;
    }
    void setHoughThreshold(int threshold) { hough_threshold = threshold; }
    void setMinLineLength(int length) { min_line_length = length; }
    void setMaxLineGap(int gap) { max_line_gap = gap; }

private:
    int frame_width;
    int frame_height;
    cv::Mat transformation_matrix;
    cv::Mat processed_frame;

    // Detection parameters
    int canny_low;
    int canny_high;
    int hough_threshold;
    int min_line_length;
    int max_line_gap;

    // pre-processing params
    cv::Scalar white_low;
    cv::Scalar white_high;
    cv::Scalar green_low;
    cv::Scalar green_high;

    cv::Size blur_kernel;

    // Adaptive threshold parameters
    int adaptive_threshold_block_size;
    int adaptive_threshold_c;

    // line detection
    float min_vert_angle;

    // Helper methods
    cv::Mat preprocessFrame(const cv::Mat &frame);
    std::vector<Line> detectLines(const cv::Mat &frame);
    std::vector<cv::Point2f> findIntersections(const std::vector<Line> &lines);
    CourtCorners findCourtCorners(const std::vector<cv::Point2f> &intersections);
    cv::Mat createCourtOverlay(const cv::Mat &frame, const CourtCorners &corners);
    cv::Point2f findIntersection(const Line &line1, const Line &line2,
                                 float x_min, float y_min, float x_max, float y_max);
    bool isValidIntersection(const cv::Point2f &point, float x_min, float y_min,
                             float x_max, float y_max);

    static std::vector<Line> mergeColinearRails(const std::vector<Line> &in, bool horizontal, float pos_tol = 12.0f);
    double angleDeg(const Line &a, const Line &b);
};

#endif // COURT_DETECTION_H
