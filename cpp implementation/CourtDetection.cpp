#include "CourtDetection.h"
#include <iostream>
#include <algorithm>

CourtDetector::CourtDetector(int width, int height)
    : frame_width(width), frame_height(height),
      canny_low(100), canny_high(200)

{
    transformation_matrix = cv::Mat::eye(3, 3, CV_32F);

    white_low = cv::Scalar(0, 0, 150);     // Much lower value threshold
    white_high = cv::Scalar(180, 80, 255); // Much higher saturation tolerance

    // Blur kernel size (5x5 is good, 3x3 for less blur, 7x7 for more)
    blur_kernel = cv::Size(5, 5);

    // Adaptive threshold parameters
    adaptive_threshold_block_size = 11; // Must be odd, larger = more smoothing
    adaptive_threshold_c = 1;           // Constant subtracted from mean

    // line detection
    min_vert_angle = 30.0;
    hough_threshold = 70;
    min_line_length = 80;
    max_line_gap = width / 30; // Original Hough params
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

    // Calculate ROI as center 3/4 of image
    int roi_width = frame.cols * 3 / 4;
    int roi_height = frame.rows * 3 / 4;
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
    // // Just use white_mask directly as the "gray" image.
    // cv::Mat gray = white_mask.clone();

    // // Step 6: Apply morphological operations to clean up noise
    // // cv::Mat cleaned;

    // // // Remove small noise with opening operation
    // // cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, blur_kernel);
    // // cv::morphologyEx(gray, cleaned, cv::MORPH_OPEN, kernel);

    // // // Connect broken lines with closing operation
    // // cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, kernel);

    // // cv::imshow("Step 6: Morphologically Cleaned", cleaned);
    // // cv::waitKey(0);

    // // Step 7: Apply adaptive threshold (tighter parameters)
    // cv::Mat binary;
    // // cv::adaptiveThreshold(cleaned, binary, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, adaptive_threshold_block_size, adaptive_threshold_c);
    // cv::adaptiveThreshold(gray, binary, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, adaptive_threshold_block_size, adaptive_threshold_c);
    // // cv::imshow("Step 7: Tight Adaptive Threshold", binary);
    // // cv::waitKey(0);

    // // Step 8: Apply Canny with MUCH tighter thresholds
    // cv::Mat canny;
    // cv::Canny(binary, canny, canny_low, canny_high); // Higher thresholds = fewer edges
    // // cv::imshow("Step 8: Tight Canny Edges", canny);
    // // cv::waitKey(0);

    // Step 9: Apply ROI mask to final result
    // cv::Mat final_result;
    // cv::bitwise_and(canny, roi_mask, final_result);
    // cv::imshow("Step 9: Final Result", final_result);
    // cv::waitKey(0);

    cv::Mat final_result;
    cv::bitwise_and(white_mask, roi_mask, final_result);
    cv::imshow("Step 9: Final Result", final_result);
    cv::waitKey(0);
    return final_result;
}

std::vector<Line> CourtDetector::detectLines(const cv::Mat &preprocessed_frame)
{

    // binary = your white-mask-based binary image (after ROI)
    // Vertical emphasis (on binary)
    // cv::Mat bin_v, kernel_v = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 21));
    // cv::morphologyEx(preprocessed_frame, bin_v, cv::MORPH_CLOSE, kernel_v);
    std::vector<cv::Vec4i> h_v;
    cv::HoughLinesP(preprocessed_frame, h_v, 1, CV_PI / 180, hough_threshold, preprocessed_frame.rows / 4, preprocessed_frame.rows / 30);

    // Horizontal emphasis (on binary)
    // cv::Mat bin_h, kernel_h = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(21, 3));
    // cv::morphologyEx(preprocessed_frame, bin_h, cv::MORPH_CLOSE, kernel_h);
    std::vector<cv::Vec4i> h_h;
    cv::HoughLinesP(preprocessed_frame, h_h, 1, CV_PI / 720, hough_threshold, min_line_length, max_line_gap);

    std::cout << "Initially found " << h_v.size() << " vertical lines" << " and " << h_h.size() << " horizontal lines" << std::endl;

    // # TODO  cleanup and do the filtering before. Leaving this here for visualisation.
    //  TODO Merge h_v and h_h → apply the angle filter above before pushing to `lines`.
    std::vector<cv::Vec4i> hough_lines;
    hough_lines.reserve(h_h.size() + h_v.size()); // preallocate memory
    hough_lines.insert(hough_lines.end(), h_h.begin(), h_h.end());
    hough_lines.insert(hough_lines.end(), h_v.begin(), h_v.end());

    std::vector<Line> lines;
    // Convert to Line structures
    for (const auto &hough_line : hough_lines)
    {
        Line line;
        line.start = cv::Point2f(hough_line[0], hough_line[1]);
        line.end = cv::Point2f(hough_line[2], hough_line[3]);

        // Calculate line length
        float length = std::sqrt(std::pow(line.end.x - line.start.x, 2) +
                                 std::pow(line.end.y - line.start.y, 2));

        if (length > frame_width / 6.0)
        {
            line.normalize();
            lines.push_back(line);
        }
    }

    std::vector<Line> horizontals, verticals;
    for (Line L : lines)
    {
        // Angle filter
        double dx = L.end.x - L.start.x, dy = L.end.y - L.start.y;
        double ang = std::abs(std::atan2(dy, dx)) * 180.0 / CV_PI;
        if (ang < 12)
            horizontals.push_back(L);
        else if (std::abs(ang - 90) < min_vert_angle)
            verticals.push_back(L);
    }
    std::cout << "Before filtering we have " << horizontals.size() << " horizontal lines" << std::endl;
    // Merge duplicates (raise tolerance for vertical rails)
    horizontals = mergeColinearRails(horizontals, /*horizontal=*/true, 12.0f);
    std::cout << "After filtering we have " << horizontals.size() << " horizontal lines" << std::endl;

    std::cout << "Before filtering we have " << verticals.size() << " vertical lines" << std::endl;
    // Merge duplicates (raise tolerance for vertical rails)
    // verticals = mergeColinearRails(verticals, /*horizontal=*/false, 25.0f);
    std::cout << "After filtering we have " << verticals.size() << " vertical lines" << std::endl;

    // Choose baselines: two longest horizontals (top/bottom)
    std::sort(horizontals.begin(), horizontals.end(),
              [](const Line &a, const Line &b)
              {
                  return a.length() > b.length();
              });

    lines.clear();
    lines.insert(lines.end(), horizontals.begin(), horizontals.end());
    lines.insert(lines.end(), verticals.begin(), verticals.end());

    std::cout << "Filtered to " << lines.size() << " long lines" << std::endl;

    // Create visualization of detected lines
    cv::Mat line_visualization;
    cv::cvtColor(preprocessed_frame, line_visualization, cv::COLOR_GRAY2BGR);

    // Draw all detected lines
    int line_number = 1;
    for (Line l : lines)
    {

        cv::line(line_visualization, l.start, l.end, cv::Scalar(0, 0, 255), 2); // Red lines

        // Add the label "line # n" at the base of the line (pt2)
        std::string label = "line # " + std::to_string(line_number);
        int fontFace = cv::FONT_HERSHEY_SIMPLEX;
        double fontScale = 0.6;
        int thickness = 1;
        int baseline = 0;
        cv::Size textSize = cv::getTextSize(label, fontFace, fontScale, thickness, &baseline);
        // Offset the label a bit below the base point for visibility
        cv::Point label_pos = cv::Point(l.end.x, l.end.y + textSize.height + 5);
        cv::putText(line_visualization, label, label_pos, fontFace, fontScale, cv::Scalar(0, 255, 0), thickness);
        line_number++;
    }

    // Show line detection results
    cv::imshow("Line Detection", line_visualization);
    std::cout << "Detected " << hough_lines.size() << " lines. Press any key to continue..." << std::endl;
    cv::waitKey(0);

    return lines;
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
    std::cout << "Looking for court corners in the " << intersections.size() << " intersections" << std::endl;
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

std::vector<Line> CourtDetector::mergeColinearRails(const std::vector<Line> &in, bool horizontal, float pos_tol)
{
    struct Rail
    {
        std::vector<Line> lines;
        float pos;   // mean position (y for horizontal, x for vertical)
        float angle; // mean angle in degrees (for vertical)
    };
    std::vector<Rail> rails;

    for (const auto &ln : in)
    {
        float ax = (ln.start.x + ln.end.x) * 0.5f;
        float ay = (ln.start.y + ln.end.y) * 0.5f;
        float pos = horizontal ? ay : ax;

        // For angle, always compute in degrees, range [-90, 90]
        float dx = ln.end.x - ln.start.x;
        float dy = ln.end.y - ln.start.y;
        float angle = std::atan2(dy, dx) * 180.0f / CV_PI; // degrees

        bool merged = false;
        for (auto &r : rails)
        {
            // For horizontal, merge by position only (as before)
            if (horizontal)
            {
                if (std::fabs(r.pos - pos) <= pos_tol)
                {
                    // Update mean position
                    r.pos = (r.pos * r.lines.size() + pos) / (r.lines.size() + 1);
                    r.lines.push_back(ln);
                    merged = true;
                    break;
                }
            }
            else
            {
                // For vertical, merge if position is close and angle is within 25 degrees of vertical
                // Vertical lines: angle near 90 or -90
                float r_angle = r.angle;
                float angle_diff = std::fabs(std::fabs(angle) - std::fabs(r_angle));
                // Accept if both are within 25 deg of vertical and angle difference is small
                if (std::fabs(std::fabs(angle) - 90.0f) <= 25.0f &&
                    std::fabs(std::fabs(r_angle) - 90.0f) <= 25.0f &&
                    std::fabs(r.pos - pos) <= pos_tol &&
                    angle_diff <= 25.0f / 2) // allow some spread in angle
                {
                    // Update mean position and mean angle
                    r.pos = (r.pos * r.lines.size() + pos) / (r.lines.size() + 1);
                    r.angle = (r.angle * r.lines.size() + angle) / (r.lines.size() + 1);
                    r.lines.push_back(ln);
                    merged = true;
                    break;
                }
            }
        }
        if (!merged)
        {
            Rail r;
            r.lines.push_back(ln);
            r.pos = pos;
            r.angle = angle;
            rails.push_back(r);
        }
    }

    // Emit merged lines
    std::vector<Line> out;
    out.reserve(rails.size());
    for (const auto &r : rails)
    {
        if (horizontal)
        {
            // Merge as before: min/max x at mean y
            float min_x = std::numeric_limits<float>::max();
            float max_x = std::numeric_limits<float>::lowest();
            for (const auto &ln : r.lines)
            {
                min_x = std::min(min_x, std::min(ln.start.x, ln.end.x));
                max_x = std::max(max_x, std::max(ln.start.x, ln.end.x));
            }
            Line L;
            L.start = {min_x, r.pos};
            L.end = {max_x, r.pos};
            L.normalize();
            out.push_back(L);
        }
        else
        {
            // For vertical: fit a line at mean angle, spanning min/max y
            // Compute mean x at r.pos, mean angle, min/max y
            float mean_angle_rad = r.angle * CV_PI / 180.0f;
            float mean_x = r.pos;
            float min_y = std::numeric_limits<float>::max();
            float max_y = std::numeric_limits<float>::lowest();
            // Project all points onto the mean line, find min/max y along that direction
            for (const auto &ln : r.lines)
            {
                min_y = std::min(min_y, std::min(ln.start.y, ln.end.y));
                max_y = std::max(max_y, std::max(ln.start.y, ln.end.y));
            }
            // The line passes through (mean_x, min_y) and (mean_x, max_y) at mean_angle
            // But to preserve the angle, we need to compute the endpoints along the mean angle
            // For a given y, x = mean_x + (y - y0) / tan(angle)
            // But for near-vertical, tan(angle) can be large, so we use sin/cos
            float dx = std::cos(mean_angle_rad);
            float dy = std::sin(mean_angle_rad);
            // For each endpoint, y = min_y/max_y, x = mean_x + (y - ay) * (dx/dy)
            // But since we want the line to span min_y to max_y, and keep the mean angle:
            // Let (x0, y0) = (mean_x, (min_y + max_y)/2)
            // The line direction is (dx, dy), so endpoints are at t = ±h/2/dy, where h = max_y - min_y
            float y0 = (min_y + max_y) * 0.5f;
            float h = max_y - min_y;
            float t1 = -h * 0.5f / dy;
            float t2 = h * 0.5f / dy;
            // Clamp dy to avoid division by zero
            if (std::fabs(dy) < 1e-4f)
            {
                // fallback: vertical line
                Line L;
                L.start = {mean_x, min_y};
                L.end = {mean_x, max_y};
                L.normalize();
                out.push_back(L);
            }
            else
            {
                Line L;
                L.start = {mean_x + t1 * dx, y0 + t1 * dy};
                L.end = {mean_x + t2 * dx, y0 + t2 * dy};
                L.normalize();
                out.push_back(L);
            }
        }
    }
    return out;
}

double CourtDetector::angleDeg(const Line &a, const Line &b)
{
    cv::Point2f da = a.end - a.start, db = b.end - b.start;
    double ang = std::abs(std::atan2(da.y, da.x) - std::atan2(db.y, db.x)) * 180.0 / CV_PI;
    if (ang > 180.0)
        ang -= 180.0;
    if (ang > 90.0)
        ang = 180.0 - ang;
    return ang; // in [0,90]
}

cv::Point2f CourtDetector::findIntersection(const Line &l1, const Line &l2,
                                            float x_min, float y_min, float x_max, float y_max)
{
    // near-orthogonality check first
    if (angleDeg(l1, l2) > 15.0)
        return {-1, -1}; // require ~right angle

    float x1 = l1.start.x, y1 = l1.start.y, x2 = l1.end.x, y2 = l1.end.y;
    float x3 = l2.start.x, y3 = l2.start.y, x4 = l2.end.x, y4 = l2.end.y;

    float denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (std::fabs(denom) < 1e-6f)
        return {-1, -1};

    // intersect infinite lines (no t/u clamping)
    float xi = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom;
    float yi = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom;

    if (xi < x_min || xi > x_max || yi < y_min || yi > y_max)
        return {-1, -1};
    return {xi, yi};
}

CourtCorners CourtDetector ::detectCourt(const cv::Mat &frame)
{
    // Preprocess frame
    cv::Mat processed = preprocessFrame(frame);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    findContours(processed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    // Sort contours in descending order of area
    std::sort(contours.begin(), contours.end(), [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
        return cv::contourArea(a) > cv::contourArea(b);
    });

    std::cout << "[DEBUG] Number of contours found: " << contours.size() << std::endl;

    // Draw contours in different colours and label them for debug
    cv::Mat contour_img;
    frame.copyTo(contour_img);
    cv::RNG rng(12345); // Random number generator for colours
    for (size_t i = 0; i < contours.size(); ++i)
    {
        // Generate a random colour for each contour
        cv::Scalar color = cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        cv::drawContours(contour_img, contours, static_cast<int>(i), color, 2);

        // Compute the centroid for label placement
        cv::Moments mu = cv::moments(contours[i]);
        int cx = 0, cy = 0;
        if (mu.m00 != 0)
        {
            cx = static_cast<int>(mu.m10 / mu.m00);
            cy = static_cast<int>(mu.m01 / mu.m00);
        }
        else if (!contours[i].empty())
        {
            cx = contours[i][0].x;
            cy = contours[i][0].y;
        }
        // Draw the label
        std::string label = "C" + std::to_string(i);
        cv::putText(contour_img, label, cv::Point(cx, cy), cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
    }
    cv::imshow("Contours Debug", contour_img);
    cv::waitKey(0);

    double maxArea = 0;
    std::vector<cv::Point2f> bestApprox;

    int contourIdx = 0;
    for (auto &c : contours)
    {
        double area = cv::contourArea(c);
        std::cout << "[DEBUG] Contour #" << contourIdx << ": area = " << area << ", points = " << c.size() << std::endl;
        contourIdx++;

        if (area < 1000)
        {
            std::cout << "    [DEBUG] Skipping contour (area < 1000)" << std::endl;
            continue; // ignore small stuff
        }

        std::vector<cv::Point2f> approx;
        cv::approxPolyDP(c, approx, arcLength(c, true) * 0.02, true);

        std::cout << "    [DEBUG] approxPolyDP points: " << approx.size();
        if (approx.size() == 4)
            std::cout << " (quadrilateral candidate)";
        std::cout << std::endl;

        // Keep quadrilaterals only
        if (approx.size() == 4 && cv::isContourConvex(approx))
        {
            std::cout << "    [DEBUG] Quadrilateral is convex. Area: " << area << std::endl;
            if (area > maxArea)
            {
                std::cout << "    [DEBUG] This is the largest quadrilateral so far (area = " << area << ")" << std::endl;
                maxArea = area;
                bestApprox = approx;
            }
        }
        else if (approx.size() == 4)
        {
            std::cout << "    [DEBUG] Quadrilateral is NOT convex, skipping." << std::endl;
        }
    }

    if (!bestApprox.empty())
    {
        std::cout << "[DEBUG] Best quadrilateral found with area: " << maxArea << std::endl;
        // Draw detected quadrilateral
        cv::polylines(frame, bestApprox, true, cv::Scalar(0, 0, 255), 3);

        // Draw corner points
        for (int i = 0; i < 4; i++)
        {
            cv::circle(frame, bestApprox[i], 8, cv::Scalar(0, 255, 0), cv::FILLED);
            cv::putText(frame, std::to_string(i), bestApprox[i], cv::FONT_HERSHEY_SIMPLEX,
                        1.0, cv::Scalar(255, 0, 0), 2);
            std::cout << "    [DEBUG] Corner " << i << ": (" << bestApprox[i].x << ", " << bestApprox[i].y << ")" << std::endl;
        }

        std::cout << "[DEBUG] Detected court corners (in order):" << std::endl;
        for (size_t i = 0; i < bestApprox.size(); ++i)
        {
            std::cout << "    Corner " << i << ": " << bestApprox[i] << std::endl;
        }

        CourtCorners corners = findCourtCorners(bestApprox);

        // Create overlay
        processed_frame = createCourtOverlay(frame, corners);
        std::cout << "[DEBUG] Court overlay created and corners returned." << std::endl;
        return corners;
    }
    else
    {
        std::cout << "[DEBUG] No valid court quadrilateral found!" << std::endl;
        return CourtCorners();
    }

    // // Detect lines
    // std::vector<Line> lines = detectLines(processed);
    // std::cout << "Detected " << lines.size() << " lines" << std::endl; // DEBUG

    // if (lines.empty())
    // {
    //     std::cerr << "Warning: No lines detected" << std::endl;
    //     return CourtCorners();
    // }

    // // Find intersections
    // std::vector<cv::Point2f> intersections = findIntersections(lines);
    // std::cout << "Found " << intersections.size() << " intersections" << std::endl; // DEBUG

    // if (intersections.size() < 4)
    // {
    //     std::cerr << "Warning: Not enough intersections found" << std::endl;
    //     return CourtCorners();
    // }

    // // Find court corners
    // CourtCorners corners = findCourtCorners(intersections);

    // TODO do we apply the perspective transform here or in the main?

    // // Calculate transformation matrix (simplified - you can enhance this)
    // // For now, just create a basic perspective transform
    // std::vector<cv::Point2f> src_points = {
    //     corners.topLeft, corners.topRight, corners.bottomLeft, corners.bottomRight};

    // // Define destination points (standardized court view)
    // std::vector<cv::Point2f> dst_points = {
    //     cv::Point2f(0, 0),
    //     cv::Point2f(640, 0),
    //     cv::Point2f(0, 480),
    //     cv::Point2f(640, 480)};

    // transformation_matrix = cv::getPerspectiveTransform(src_points, dst_points);
}
