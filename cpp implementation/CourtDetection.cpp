#include "CourtDetection.h"
#include <iostream>
#include <algorithm>

CourtDetector::CourtDetector(int width, int height)
    : frame_width(width), frame_height(height),
      canny_low(100), canny_high(200),                                     // Back to original stricter thresholds
      hough_threshold(150), min_line_length(100), max_line_gap(width / 10) // Original Hough params
{
    transformation_matrix = cv::Mat::eye(3, 3, CV_32F);

    white_low = cv::Scalar(0, 0, 150);     // Much lower value threshold
    white_high = cv::Scalar(180, 80, 255); // Much higher saturation tolerance

    // Blur kernel size (5x5 is good, 3x3 for less blur, 7x7 for more)
    blur_kernel = cv::Size(5, 5);

    // Adaptive threshold parameters
    adaptive_threshold_block_size = 11; // Must be odd, larger = more smoothing
    adaptive_threshold_c = 1;           // Constant subtracted from mean
}

cv::Mat CourtDetector::preprocessFrame(const cv::Mat &frame)
{
    // Step 0: Apply Gaussian blur to reduce noise
    cv::Mat blur;
    cv::GaussianBlur(frame, blur, blur_kernel, 1.5);
    cv::imshow("Step 0: Initial Blur", blur);
    cv::waitKey(0);

    // Step 1: Create ROI mask for court center
    cv::Mat roi_mask = cv::Mat::zeros(frame.size(), CV_8UC1);

    // Calculate ROI as center 2/3 of image
    int roi_width = frame.cols * 2 / 3;
    int roi_height = frame.rows * 2 / 3;
    int roi_x = (frame.cols - roi_width) / 2;
    int roi_y = (frame.rows - roi_height) / 2;

    cv::Point roi_pts[4] = {
        cv::Point(roi_x, roi_y),                          // top-left
        cv::Point(roi_x + roi_width, roi_y),              // top-right
        cv::Point(roi_x + roi_width, roi_y + roi_height), // bottom-right
        cv::Point(roi_x, roi_y + roi_height)              // bottom-left
    };
    cv::fillConvexPoly(roi_mask, roi_pts, 4, cv::Scalar(255));

    // Step 2: Apply ROI mask to frame
    cv::Mat roi_frame;
    blur.copyTo(roi_frame, roi_mask);

    // Step 3: Create WHITE-ONLY mask (much stricter)
    cv::Mat hsv_temp;
    cv::cvtColor(roi_frame, hsv_temp, cv::COLOR_BGR2HSV);

    // VERY strict white mask - only pure white lines
    cv::Mat white_mask;
    cv::inRange(hsv_temp, white_low, white_high, white_mask);

    // Show white mask
    cv::imshow("Step 3: Strict White Mask", white_mask);
    cv::waitKey(0);

    // Step 5: The white_mask is already single-channel (binary), so no need to convert to grayscale.
    // Just use white_mask directly as the "gray" image.
    cv::Mat gray = white_mask.clone();

    // Step 6: Apply morphological operations to clean up noise
    // cv::Mat cleaned;

    // // Remove small noise with opening operation
    // cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, blur_kernel);
    // cv::morphologyEx(gray, cleaned, cv::MORPH_OPEN, kernel);

    // // Connect broken lines with closing operation
    // cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, kernel);

    // cv::imshow("Step 6: Morphologically Cleaned", cleaned);
    // cv::waitKey(0);

    // Step 7: Apply adaptive threshold (tighter parameters)
    cv::Mat binary;
    // cv::adaptiveThreshold(cleaned, binary, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, adaptive_threshold_block_size, adaptive_threshold_c);
    cv::adaptiveThreshold(gray, binary, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, adaptive_threshold_block_size, adaptive_threshold_c);
    cv::imshow("Step 7: Tight Adaptive Threshold", binary);
    cv::waitKey(0);

    // Step 8: Apply Canny with MUCH tighter thresholds
    cv::Mat canny;
    cv::Canny(binary, canny, 150, 200); // Higher thresholds = fewer edges
    cv::imshow("Step 8: Tight Canny Edges", canny);
    cv::waitKey(0);

    // Step 9: Apply ROI mask to final result
    cv::Mat final_result;
    cv::bitwise_and(canny, roi_mask, final_result);
    cv::imshow("Step 9: Final Result", final_result);
    cv::waitKey(0);

    return final_result;
}

std::vector<Line> CourtDetector::detectLines(const cv::Mat &frame)
{
    std::vector<Line> lines;

    // Use HoughLinesP for probabilistic line detection
    std::vector<cv::Vec4i> hough_lines;
    cv::HoughLinesP(frame, hough_lines, 1, CV_PI / 180, hough_threshold,
                    min_line_length, max_line_gap);

    // Create visualization of detected lines
    cv::Mat line_visualization;
    cv::cvtColor(frame, line_visualization, cv::COLOR_GRAY2BGR);

    // Draw all detected lines
    for (const auto &hough_line : hough_lines)
    {
        cv::Point pt1(hough_line[0], hough_line[1]);
        cv::Point pt2(hough_line[2], hough_line[3]);
        cv::line(line_visualization, pt1, pt2, cv::Scalar(0, 0, 255), 2); // Red lines
    }

    // Show line detection results
    cv::imshow("Line Detection", line_visualization);
    std::cout << "Detected " << hough_lines.size() << " lines. Press any key to continue..." << std::endl;
    cv::waitKey(0);

    // Convert to Line structures
    for (const auto &hough_line : hough_lines)
    {
        Line line;
        line.start = cv::Point2f(hough_line[0], hough_line[1]);
        line.end = cv::Point2f(hough_line[2], hough_line[3]);

        // Calculate line length
        float length = std::sqrt(std::pow(line.end.x - line.start.x, 2) +
                                 std::pow(line.end.y - line.start.y, 2));

        // The original code used (line.end.y - line.end.y), which is always zero.
        // To compute the angle of the line with respect to the horizontal axis,
        // use atan2(deltaY, deltaX):
        double angle = abs(atan2(line.end.y - line.start.y, line.end.x - line.start.x) * 180.0 / CV_PI);
        std::cout << "New line. angle is: " << angle << " Length: " << length << std::endl;
        if ((fabs(angle) < 10 || fabs(angle) > 60) && length > 150)
        {
            // keep only near-horizontal and near-vertical lines
            std::cout << "Keeping line. angle is: " << angle << " Length: " << length << std::endl;
            line.normalize();
            lines.push_back(line);
        }
    }

    std::cout << "Filtered to " << lines.size() << " long lines" << std::endl;
    return lines;
}

cv::Point2f CourtDetector::findIntersection(const Line &line1, const Line &line2,
                                            float x_min, float y_min, float x_max, float y_max)
{
    // Calculate intersection using parametric line equations
    float x1 = line1.start.x, y1 = line1.start.y;
    float x2 = line1.end.x, y2 = line1.end.y;
    float x3 = line2.start.x, y3 = line2.start.y;
    float x4 = line2.end.x, y4 = line2.end.y;

    // Calculate denominator
    float denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (std::abs(denom) < 1e-10)
    {
        return cv::Point2f(-1, -1); // Lines are parallel
    }

    // Calculate intersection point
    float t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom;
    float u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom;

    // Check if intersection is within line segments
    if (t < 0 || t > 1 || u < 0 || u > 1)
    {
        return cv::Point2f(-1, -1);
    }

    // Calculate intersection coordinates
    float x = x1 + t * (x2 - x1);
    float y = y1 + t * (y2 - y1);

    // Check if intersection is within bounds
    if (x < x_min || x > x_max || y < y_min || y > y_max)
    {
        return cv::Point2f(-1, -1);
    }

    return cv::Point2f(x, y);
}

bool CourtDetector::isValidIntersection(const cv::Point2f &point, float x_min, float y_min,
                                        float x_max, float y_max)
{
    return point.x >= x_min && point.x <= x_max &&
           point.y >= y_min && point.y <= y_max;
}

std::vector<cv::Point2f> CourtDetector::findIntersections(const std::vector<Line> &lines)
{
    std::vector<cv::Point2f> intersections;

    // Focus on the middle 2/3rds where the court actually is
    float x_margin = frame_width / 6.0f; // 1/6 from each side = middle 2/3rds
    float y_margin = frame_height / 6.0f;

    float x_min = x_margin;
    float x_max = frame_width - x_margin;
    float y_min = y_margin;
    float y_max = frame_height - y_margin;

    std::cout << "Searching intersections in COURT AREA: (" << x_min << "," << y_min << ") to (" << x_max << "," << y_max << ")" << std::endl;

    // Find all valid intersections within the court area
    for (size_t i = 0; i < lines.size(); i++)
    {
        for (size_t j = i + 1; j < lines.size(); j++)
        {
            cv::Point2f intersection = findIntersection(lines[i], lines[j],
                                                        x_min, y_min, x_max, y_max);
            if (intersection.x >= 0 && intersection.y >= 0)
            {
                intersections.push_back(intersection);
                std::cout << "Found court intersection at (" << intersection.x << "," << intersection.y << ")" << std::endl;
            }
        }
    }

    std::cout << "Found " << intersections.size() << " intersections in court area" << std::endl;
    return intersections;
}

CourtCorners CourtDetector::findCourtCorners(const std::vector<cv::Point2f> &intersections)
{
    if (intersections.size() < 4)
    {
        std::cerr << "Warning: Not enough intersections found for court corners" << std::endl;
        return CourtCorners();
    }

    // Find the 4 most extreme points within the court area
    cv::Point2f top_left, top_right, bottom_left, bottom_right;

    // Initialize with first valid point
    top_left = top_right = bottom_left = bottom_right = intersections[0];

    for (const auto &point : intersections)
    {
        // Top-left: minimum x, minimum y
        if (point.x < top_left.x && point.y < top_left.y)
        {
            top_left = point;
        }

        // Top-right: maximum x, minimum y
        if (point.x > top_right.x && point.y < top_right.y)
        {
            top_right = point;
        }

        // Bottom-left: minimum x, maximum y
        if (point.x < bottom_left.x && point.y > bottom_left.y)
        {
            bottom_left = point;
        }

        // Bottom-right: maximum x, maximum y
        if (point.x > bottom_right.x && point.y > bottom_right.y)
        {
            bottom_right = point;
        }
    }

    std::cout << "Court corners - TL:(" << top_left.x << "," << top_left.y
              << ") TR:(" << top_right.x << "," << top_right.y
              << ") BL:(" << bottom_left.x << "," << bottom_left.y
              << ") BR:(" << bottom_right.x << "," << bottom_right.y << ")" << std::endl;

    return CourtCorners(top_left, top_right, bottom_left, bottom_right);
}

cv::Mat CourtDetector::createCourtOverlay(const cv::Mat &frame, const CourtCorners &corners)
{
    cv::Mat overlay = frame.clone();

    // Draw the search area (middle 2/3rds)
    float x_margin = frame_width / 6.0f;
    float y_margin = frame_height / 6.0f;
    cv::Rect search_area(x_margin, y_margin, frame_width - 2 * x_margin, frame_height - 2 * y_margin);
    cv::rectangle(overlay, search_area, cv::Scalar(255, 255, 0), 2); // Yellow rectangle

    // Draw court boundaries
    cv::line(overlay, corners.topLeft, corners.topRight, cv::Scalar(0, 0, 255), 2);
    cv::line(overlay, corners.bottomLeft, corners.bottomRight, cv::Scalar(0, 0, 255), 2);
    cv::line(overlay, corners.topLeft, corners.bottomLeft, cv::Scalar(0, 0, 255), 2);
    cv::line(overlay, corners.topRight, corners.bottomRight, cv::Scalar(0, 0, 255), 2);

    // Draw corner points
    cv::circle(overlay, corners.topLeft, 5, cv::Scalar(255, 0, 255), -1);
    cv::circle(overlay, corners.topRight, 5, cv::Scalar(255, 0, 255), -1);
    cv::circle(overlay, corners.bottomLeft, 5, cv::Scalar(255, 0, 255), -1);
    cv::circle(overlay, corners.bottomRight, 5, cv::Scalar(255, 0, 255), -1);

    // Add labels
    cv::putText(overlay, "Court Search Area", cv::Point(x_margin + 10, y_margin + 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 0), 2);

    return overlay;
}

CourtCorners CourtDetector::detectCourt(const cv::Mat &frame)
{
    // Preprocess frame
    cv::Mat processed = preprocessFrame(frame);

    // Detect lines
    std::vector<Line> lines = detectLines(processed);
    std::cout << "Detected " << lines.size() << " lines" << std::endl; // DEBUG

    if (lines.empty())
    {
        std::cerr << "Warning: No lines detected" << std::endl;
        return CourtCorners();
    }

    // Find intersections
    std::vector<cv::Point2f> intersections = findIntersections(lines);
    std::cout << "Found " << intersections.size() << " intersections" << std::endl; // DEBUG

    if (intersections.size() < 4)
    {
        std::cerr << "Warning: Not enough intersections found" << std::endl;
        return CourtCorners();
    }

    // Find court corners
    CourtCorners corners = findCourtCorners(intersections);

    // Create overlay
    processed_frame = createCourtOverlay(frame, corners);

    // Calculate transformation matrix (simplified - you can enhance this)
    // For now, just create a basic perspective transform
    std::vector<cv::Point2f> src_points = {
        corners.topLeft, corners.topRight, corners.bottomLeft, corners.bottomRight};

    // Define destination points (standardized court view)
    std::vector<cv::Point2f> dst_points = {
        cv::Point2f(0, 0),
        cv::Point2f(640, 0),
        cv::Point2f(0, 480),
        cv::Point2f(640, 480)};

    transformation_matrix = cv::getPerspectiveTransform(src_points, dst_points);

    return corners;
}