#include <QCoreApplication>
#include <QCommandLineParser>
#include <QDebug>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>

#include "yolo26models.h"

constexpr int target = 640;

static const std::string kWinMain = "OpenCV + YOLO26";
static const std::string kWinMask = "Mask";
static const std::string kWinDepth = "Depth";

static const cv::Mat lbox = cv::Mat(target, target, CV_8UC3, cv::Scalar(114, 114, 114));

struct Detection {
    cv::Rect2f box;
    float score;
    int cls;
    std::vector<cv::Point3f> pose;
    cv::Mat mask;
};

struct LumaLUT {
    float b[256];
    float g[256];
    float r[256];

    LumaLUT()
    {
        for (uint i = 0; i < 256; ++i) {
            b[i] = 0.0722f * i;
            g[i] = 0.7152f * i;
            r[i] = 0.2126f * i;
        }
    }

    uint8_t operator()(uint8_t B, uint8_t G, uint8_t R) const
    {
        return static_cast<uint8_t>(cvRound(b[B] + g[G] + r[R]));
    }

    uint8_t luma(uint8_t B, uint8_t G, uint8_t R)
    {
        return static_cast<uint8_t>(cvRound(0.0722 * B + 0.7152 * G + 0.2126 * R));
    }
};



struct WaveForm {
    cv::Mat counts;
    cv::Mat flut;
    uint height;
    uint width;

    struct LumaLUT lut;

    WaveForm(uint h=256, uint w=1280) {
        counts = cv::Mat::zeros(h, w, CV_32SC1);
        height=h;
        width=w;
        flut=makeFalseColorLUT();
    }

    cv::Mat makeFalseColorLUT()
    {
        // Exposure level and corresponding BGR color.
        struct Stop {
            int level;
            cv::Vec3b color;
        };

        const std::array<Stop, 9> stops = {{
            {  0, { 64,   0,  64}}, // Deep purple
            { 16, {255,   0,   0}}, // Blue
            { 32, {255, 255,   0}}, // Cyan
            { 64, {  0, 255,   0}}, // Green
            { 96, {128, 128, 128}}, // Gray
            {160, {  0, 255, 255}}, // Yellow
            {192, {  0, 165, 255}}, // Orange
            {224, {  0,   0, 255}}, // Red
            {255, {255,   0, 255}}  // Magenta
        }};

        cv::Mat lut(1, 256, CV_8UC3);

        for (int i = 0; i < 256; ++i) {
            size_t s = 0;

            while (s + 1 < stops.size() - 1 && i > stops[s + 1].level) {
                ++s;
            }

            const auto &a = stops[s];
            const auto &b = stops[s + 1];

            const float t = std::clamp(float(i - a.level) / (b.level - a.level), 0.0f, 1.0f);

            for (int c = 0; c < 3; ++c) {
                lut.at<cv::Vec3b>(0, i)[c] = cv::saturate_cast<uchar>(a.color[c] * (1.0f - t) + b.color[c] * t);
            }
        }

        return lut;
    }

    cv::Mat falseRGBFrame(const cv::Mat &frame)
    {
        cv::Mat falseColor;

        cv::LUT(frame, flut, falseColor);

        return falseColor;
    }

    cv::Mat fromRGBFrame(const cv::Mat &frame)
    {
        if (frame.empty() || frame.type() != CV_8UC3)
            return {};

        const int fwidth = frame.cols;
        const int fheight = frame.rows;

        counts.setZero();

        for (int y = 0; y < fheight; ++y) {
            const cv::Vec3b *row = frame.ptr<cv::Vec3b>(y);

            for (int x = 0; x < fwidth; x++) {
                const uint8_t B = row[x][0];
                const uint8_t G = row[x][1];
                const uint8_t R = row[x][2];

                const uint8_t Y = lut(R,G,B);

                // Map black to the bottom and white to the top.
                const uint wy = height - 1 - Y;

                ++counts.at<uint>(wy, x);
            }
        }

        // Convert accumulated counts to visible intensity.
        cv::Mat display;
        cv::normalize(counts, display, 0, 255, cv::NORM_MINMAX);
        display.convertTo(display, CV_8UC1);

        return display;
    }

    cv::Mat operator()(const cv::Mat &frame)
    {
        return fromRGBFrame(frame);
    }
};

struct WaveForm wf(256, 1280);

struct Options {
    bool bin=false;
    bool blur=false;
    bool pred=true;
    bool reid=false;
    bool contour=false;
    bool paused=false;
    bool showdepth=false;
    bool gpu=false;
    bool waveform=false;
    bool falsecolor=false;
};

struct Options opt;

cv::TickMeter tm;
double fps=0;
int cneti=0;

Yolo26Models *models;
Yolo26Models *dmodels;
Yolo26Models *remodels;

std::vector<Model> base_models = {
    {"yolo26n.onnx","Yolo26n"},
    {"yolo26n-pose.onnx","Yolo26n Pose"},
    {"yolo26n-seg.onnx","Yolo26n Seg"},

    {"yolo26s.onnx","Yolo26s"},
    {"yolo26s-pose.onnx","Yolo26s pose"},
    {"yolo26s-seg.onnx","Yolo26s seg"},

    {"yolo26m.onnx","Yolo26m"},
    {"yolo26m-pose.onnx","Yolo26m pose"},
    {"yolo26m-seg.onnx","Yolo26m seg"},

    {"yolo26l.onnx","Yolo26l"},
    {"yolo26l-pose.onnx","Yolo26l pose"},
    {"yolo26l-seg.onnx","Yolo26l seg"}
};

std::vector<Model> depth_models = {
    {"yolo26n-depth.onnx","Yolo26n Depth"},
    {"yolo26s-depth.onnx","Yolo26s Depth"},
    {"yolo26m-depth.onnx","Yolo26m Depth"},
    {"yolo26l-depth.onnx","Yolo26l Depth"}
};

std::vector<Model> reid_models = {
    {"yolo26n-reid.onnx","Yolo26n ReID"},
    {"yolo26s-reid.onnx","Yolo26s ReID"}
};

cv::dnn::Net *cnet;
std::string cname;

cv::dnn::Net *dnet;
std::string dname;

cv::Mat waveformUYVY(const uint8_t *data, int width, int height, int rowBytes, int waveformHeight = 256)
{
    cv::Mat counts = cv::Mat::zeros(waveformHeight, width, CV_16UC1);

    for (int y = 0; y < height; ++y) {
        const uint8_t *row = data + y * rowBytes;

        for (int x = 0; x < width; ++x) {
            // UYVY byte order: U0 Y0 V0 Y1
            const int Y = row[x * 2 + 1];

            // Limited-range 8-bit Y: 16 = 0 IRE, 235 = 100 IRE.
            // Display range here is -20 to 120 IRE.
            const float ire = (Y - 16) * (100.0f / 219.0f);

            int level = cvRound((ire + 20.0f) * (waveformHeight - 1) / 140.0f);

            level = std::clamp(level, 0, waveformHeight - 1);

            // Invert Y so higher signal levels appear at the top.
            auto &count = counts.at<uint16_t>(
                waveformHeight - 1 - level, x);

            if (count < 65535)
                ++count;
        }
    }

    // Logarithmic mapping reveals both sparse and dense regions.
    cv::Mat countsFloat, display;
    counts.convertTo(countsFloat, CV_32F);
    cv::log(countsFloat + 1.0f, countsFloat);

    cv::normalize(countsFloat, display, 0, 255, cv::NORM_MINMAX);
    display.convertTo(display, CV_8UC1);

    return display;
}



void blend(const cv::Mat &bg, const cv::Mat &fg, const cv::Mat &mask, cv::Mat &res)
{
    static cv::Mat mf,m3,f1,f2;

    try {
        bg.convertTo(f1, CV_32FC1, 1.0 / 255.0);
        fg.convertTo(f2, CV_32FC1, 1.0 / 255.0);

        // blend with mask
        cv::multiply(f1, cv::Scalar(1.0, 1.0, 1.0)-m3, f1);
        cv::multiply(f2, m3, f2);

        cv::add(f1, f2, res);
    } catch (const cv::Exception& ex) {
        res=fg;
    }
}

void blendColor(cv::Mat &bg, const cv::Scalar &fg, const cv::Mat &mask)
{
    qDebug("A");
    cv::Mat roiF;
    bg.convertTo(roiF, CV_32FC3);

    qDebug("A");
    cv::Mat alpha3;
    cv::merge(std::vector<cv::Mat>{mask, mask, mask}, alpha3);
    qDebug("BBB");

    cv::Mat roiF1 = roiF.mul(1.0f - alpha3);
    qDebug("CCCCC");
    cv::Mat roiF2 = roiF.mul(alpha3);
    qDebug("B");
    //roiF=roiF1+roiF2;
    cv::Mat b=roiF1+roiF2;
    qDebug("C");
    roiF.convertTo(bg, CV_8UC3);
}

cv::Mat decodeMask(const cv::Mat& coefficients, const cv::Mat& proto, const cv::Rect2f& box640)
{
    cv::Mat mask640;

    const int maskDim     = proto.size[1];
    const int protoHeight = proto.size[2];
    const int protoWidth  = proto.size[3];

    cv::Mat protoMat = proto.reshape(1, maskDim);

    // mask coefficients × prototypes
    cv::Mat mask = coefficients * protoMat;
    mask = mask.reshape(1, protoHeight);

    // sigmoid
    cv::exp(-mask, mask);
    mask = 1.0f / (1.0f + mask);

    // Convert 640x640 detection box to prototype coordinates.
    const float sx = static_cast<float>(protoWidth) / 640.0f;
    const float sy = static_cast<float>(protoHeight) / 640.0f;

    cv::Rect2f protoBox(
        box640.x      * sx,
        box640.y      * sy,
        box640.width  * sx,
        box640.height * sy
        );

    // Crop mask from detection box
    cv::Rect crop(
        cvFloor(protoBox.x),
        cvFloor(protoBox.y),
        cvCeil(protoBox.width),
        cvCeil(protoBox.height)
        );

    crop &= cv::Rect(0, 0, protoWidth, protoHeight);

    if (crop.empty())
        return {};

    auto bmax = cv::Rect2f(0, 0, 640, 640);

    cv::resize(mask, mask640, cv::Size(640, 640));
    //cv::rectangle(mask640, box640, cv::Scalar(255, 255, 255), 2);

    return mask640(box640 & bmax);
}

cv::Mat visualize_depth(const cv::Mat& depth, bool colorize=false)
{
    cv::Mat vdepth;

    double minVal, maxVal;
    cv::minMaxLoc(depth, &minVal, &maxVal);
    depth.convertTo(vdepth, CV_8U, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));

    if (colorize) {
        cv::Mat vcolor;
        cv::applyColorMap(vdepth, vcolor, cv::COLORMAP_TURBO);
        return vcolor;
    }

    return vdepth;
}

cv::Mat depth(cv::dnn::Net& net, const cv::Mat& frame)
{
    cv::Mat resized;

    cv::resize(frame, resized, cv::Size(768, 768));

    cv::Mat blob = cv::dnn::blobFromImage(resized, 1.0/255.0, {768, 768}, cv::Scalar(), true, false);
    net.setInput(blob);

    cv::Mat dep = net.forward();

    const int height = dep.size[2];
    const int width  = dep.size[3];

    cv::Mat depthm = dep.reshape(1, height);

    cv::resize(depthm, resized, frame.size());

    return resized;
}

cv::Mat reid(cv::dnn::Net& net, const cv::Mat& frame)
{
    cv::Mat resized;

    cv::resize(frame, resized, cv::Size(448, 448));

    cv::Mat blob = cv::dnn::blobFromImage(resized, 1.0/255.0, {448, 448}, cv::Scalar(), true, false);
    net.setInput(blob);

    cv::Mat embedding = net.forward();

    cv::normalize(
        embedding,
        embedding,
        1.0,
        0.0,
        cv::NORM_L2
        );

    return embedding;
}

cv::Mat visualize_embedding(const cv::Mat& embedding, bool colorize=false)
{
    double minVal, maxVal;
    cv::minMaxLoc(embedding, &minVal, &maxVal);

    cv::Mat normalized;
    embedding.convertTo(
        normalized,
        CV_8U,
        255.0 / (maxVal - minVal),
        -minVal * 255.0 / (maxVal - minVal)
        );

    cv::Mat visualization;
    cv::applyColorMap(
        normalized,
        visualization,
        cv::COLORMAP_TURBO
        );

    cv::resize(
        visualization,
        visualization,
        cv::Size(512, 50),
        0, 0,
        cv::INTER_NEAREST
        );

    return visualization;
}

void visualize_embedding(cv::Mat &frame, const cv::Mat &e, const cv::Point2i &p)
{
    cv::Mat eg;
    e.convertTo(eg, CV_8U, 127.5, 127.5);
    cv::resize(eg, eg, cv::Size(512, 32), 0, 0, cv::INTER_NEAREST);
    cv::Mat roi=frame(cv::Rect(p.x, p.y, 512, 32));
    cv::cvtColor(eg, eg, cv::COLOR_GRAY2BGR);
    eg.copyTo(roi);
}

void debug_outputs(const std::vector<cv::Mat> &outputs)
{
    qDebug() << "Outputs:" << outputs.size();

    for (size_t i = 0; i < outputs.size(); ++i) {
        cv::Mat out = outputs[i];
        qDebug() << "Output" << out.dims;
        for (int i = 0; i < out.dims; ++i)
            qDebug() << "size[" << i << "] = " << out.size[i];
    }
}

std::vector<Detection> detect(cv::dnn::Net& net, const cv::Mat& frame, float conf_thres, bool bin)
{
    const float scale = std::min(
        static_cast<float>(target) / frame.cols,
        static_cast<float>(target) / frame.rows
        );

    cv::Size newSize(cvRound(frame.cols * scale), cvRound(frame.rows * scale) );

    cv::Mat resized;
    cv::resize(frame, resized, newSize);

    const int dx = target - newSize.width;
    const int dy = target - newSize.height;

    const int ox = (target - resized.cols) / 2;
    const int oy = (target - resized.rows) / 2;

    resized.copyTo(lbox(cv::Rect(ox, oy, resized.cols, resized.rows)));

    cv::Mat blob = cv::dnn::blobFromImage(lbox, 1.0/255.0, {640, 640}, cv::Scalar(), true, false);
    net.setInput(blob);

    std::vector<cv::Mat> outputs;
    net.forward(outputs);
    cv::Mat out = outputs[0];

    const int rows = out.size[out.dims - 2], cols = out.size[out.dims - 1];
    const float* p = reinterpret_cast<const float*>(out.data);

    std::vector<Detection> dets;
    for (size_t i = 0; i < rows; i++) {
        const float* row = p + (size_t)i * cols;

        if (row[4] < conf_thres)
            continue;

        Detection d;
        // Scale the 640x640 output to frame size
        d.box = cv::Rect2f(
            std::clamp((row[0]-dx/2)/scale, 0.0f, (float)frame.size().width ),
            std::clamp((row[1]-dy/2)/scale, 0.0f, (float)frame.size().height ),
            (row[2]-row[0])/scale,
            (row[3]-row[1])/scale);
        d.score = row[4];
        d.cls = (int)row[5];

        switch (cols) {
        case 6: // Detection, do nothing extra
            break;
        case 57: // Pose points (x,y,c)
            for (size_t p = 0; p < 17; p++) {
                auto pp=cv::Point3f((row[6+p*3]-dx/2)/scale, (row[6+p*3+1]-dy/2)/scale, row[6+p*3+2]);
                d.pose.push_back(pp);
            }
            break;        
        case 38: // Seg mask coefficients
            if (d.cls==0)
            {
                cv::Mat mout = outputs[1];
                cv::Mat coeffs(1, 32, CV_32F);

                for (size_t p = 0; p < 32; p++) {
                    coeffs.at<float>(0, p)=row[6+p];
                }
                std::string e;

                auto b640=cv::Rect2f(
                    (row[0]),
                    (row[1]),
                    (row[2]-row[0]),
                    (row[3]-row[1]));

                // Get mask in detection box size
                d.mask=decodeMask(coeffs, mout, b640);
            }
            break;
        default:
            debug_outputs(outputs);
        }

        dets.push_back(d);
    }
    return dets;
}

// #define FHD 1

cv::Point2f point3to2(const cv::Point3f &p3)
{
    return cv::Point2f(p3.x, p3.y);
}

void set_current_network(int i)
{
    cnet=&models->net(i);
    tm.reset();
    fps=0;
    cneti=i;
    cname=models->name(i);
}

void set_current_depth_network(int i)
{
    dnet=&dmodels->net(i);
    dname=dmodels->name(i);
}

/**
 *
 * Draw a pose line, but only if both points are over threshold
 */
void posel(cv::Mat &frame, std::vector<cv::Point3f> pose, int f, int t, const cv::Scalar color)
{
    if (pose[f].z<0.6 || pose[t].z<0.6)
        return;

    cv::line(frame, point3to2(pose[f]), point3to2(pose[t]), color, 2);
}

void visualize_pose(cv::Mat &frame, const std::vector<cv::Point3f> pose)
{
    for (size_t pi=0; pi<pose.size(); pi++) {
        auto cp=pose[pi];
        // ignore low points
        if (cp.z>0.5) {
            auto p=point3to2(cp);
            cv::circle(frame, p, 4, cv::Scalar(255, 160, 160), 2);
            std::string pl = cv::format("%zu (%.2f)", pi, cp.z);
            putText(frame, pl, p, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 0), 1);
        }
    }
    // Nose to eye
    posel(frame, pose, 0, 1, cv::Scalar(0,150,255));
    posel(frame, pose, 1, 3, cv::Scalar(0,150,255));

    // Nose to eye
    posel(frame, pose, 0, 2, cv::Scalar(0,120,255));
    posel(frame, pose, 2, 4, cv::Scalar(0,120,255));

    // Shoulders
    posel(frame, pose, 5, 6, cv::Scalar(60,180,255));

    // hand
    posel(frame, pose, 6, 8, cv::Scalar(60,180,255));
    posel(frame, pose, 8, 10, cv::Scalar(60,180,255));

    posel(frame, pose, 5, 7, cv::Scalar(60,180,255));
    posel(frame, pose, 7, 9, cv::Scalar(60,180,255));

    // body
    posel(frame, pose, 5, 11, cv::Scalar(160,180,255));
    posel(frame, pose, 6, 12, cv::Scalar(160,180,255));

    // Feet
    posel(frame, pose, 11, 12, cv::Scalar(255,180,255));

    posel(frame, pose, 12, 14, cv::Scalar(255,180,255));
    posel(frame, pose, 14, 16, cv::Scalar(255,180,255));

    posel(frame, pose, 11, 13, cv::Scalar(255,180,255));
    posel(frame, pose, 13, 15, cv::Scalar(255,180,255));
}

int main(int argc, char *argv[])
{
    cv::VideoCapture cap;
    cv::VideoWriter writer, dwriter, mwriter;
    QString file, outfile, moutfile, doutfile;
    int camera=0;
    cv::Mat frame;
    bool run=true;
    bool dcolor=false;
    int f=0;
    int mbase=0,mindex=0;
    double thres=0.6,scale=1.0;

    QCoreApplication app(argc, argv);
    QCommandLineParser parser;

    QCommandLineOption cameraOption("c", "Camera ID", "camera");
    parser.addOption(cameraOption);

    QCommandLineOption inputOption("i", "Input video file.", "file");
    parser.addOption(inputOption);

    QCommandLineOption outputOption("o", "Output video file.", "file");
    parser.addOption(outputOption);

    QCommandLineOption maskOutputOption("om", "Output mask video file.", "file");
    parser.addOption(maskOutputOption);

    QCommandLineOption depthOutputOption("od", "Output depth video file.", "file");
    parser.addOption(depthOutputOption);

    QCommandLineOption modelOption("b", "Model base path.", "path");
    parser.addOption(modelOption);

    QCommandLineOption defaultModelOption("m", "Start with given model size (0-3).", "model");
    parser.addOption(defaultModelOption);

    QCommandLineOption defaultModelTypeOption("t", "Start with given model type (0-2).", "type");
    parser.addOption(defaultModelTypeOption);

    QCommandLineOption scaleOption("s", "Scale frame down", "scale");
    parser.addOption(scaleOption);

    QCommandLineOption gpuOption("g", "Force CUDA gpu");
    parser.addOption(gpuOption);

    parser.process(app);

    models=new Yolo26Models(base_models);
    dmodels=new Yolo26Models(depth_models);
    remodels=new Yolo26Models(reid_models);

    if (parser.isSet(gpuOption)) {
        opt.gpu=true;
        qDebug() << "GPU Enabled";
    }

    if (parser.isSet(inputOption)) {
        file=parser.value(inputOption);
        camera=-1;
        qDebug() << "Input file " << file;
    }

    if (parser.isSet(maskOutputOption)) {
        doutfile=parser.value(maskOutputOption);
        qDebug() << "Mask Output file " << file;
    }

    if (parser.isSet(depthOutputOption)) {
        moutfile=parser.value(depthOutputOption);
        qDebug() << "Depth Output file " << file;
    }

    if (parser.isSet(outputOption)) {
        outfile=parser.value(outputOption);
        qDebug() << "Output file " << outfile;
    }

    if (parser.isSet(cameraOption)) {
        camera=parser.value(cameraOption).toInt();
        qDebug() << "Camera set to " << camera;
    }

    if (parser.isSet(scaleOption)) {
        scale=parser.value(scaleOption).toFloat();
        qDebug() << "Scale set to " << scale;
    }

    if (parser.isSet(modelOption)) {
        models->setBasepath(parser.value(modelOption).toStdString());
        dmodels->setBasepath(parser.value(modelOption).toStdString());
        remodels->setBasepath(parser.value(modelOption).toStdString());
        //qDebug() << "Loading models from " << basepath;
    }

    if (parser.isSet(defaultModelOption)) {
        mbase=parser.value(defaultModelOption).toInt();
        mbase=std::clamp(mbase,0,3);
        qDebug() << "Model base set to " << mbase;
    }

    if (parser.isSet(defaultModelTypeOption)) {
        mindex=parser.value(defaultModelTypeOption).toInt();
        mindex=std::clamp(mindex,0,2);
        qDebug() << "Model type set to " << mindex;
    }

    models->setGpu(opt.gpu);
    dmodels->setGpu(opt.gpu);
    remodels->setGpu(opt.gpu);

    models->load();
    dmodels->load();
    remodels->load();

    set_current_network(3 * mbase + mindex);
    set_current_depth_network(0);

    if (camera>-1) {
        cap.open(camera);
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
#ifdef FHD
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 1920);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 1080);
#else
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
#endif
    } else {
        cap.open(file.toStdString());
    }

    if (!cap.isOpened()) {
        printf("Failed to open video input\n");
        return 1;
    }

    int frame_width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int frame_height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double frame_fps = cap.get(cv::CAP_PROP_FPS);

    qDebug() << "Input frame " << frame_width << frame_height << frame_fps;

    if (scale!=1.0 && scale>0.0) {
        frame_width=(float)frame_width*scale;
        frame_height=(float)frame_height*scale;
    }

    qDebug() << "Output frame " << frame_width << frame_height << frame_fps;

    if (!outfile.isEmpty()) {
        writer.open(outfile.toStdString(), cv::VideoWriter::fourcc('X', '2', '6', '4'), frame_fps, cv::Size(frame_width, frame_height));
    }

    if (!doutfile.isEmpty()) {
        dwriter.open(doutfile.toStdString(), cv::VideoWriter::fourcc('X', '2', '6', '4'), frame_fps, cv::Size(frame_width, frame_height));
    }

    if (!moutfile.isEmpty()) {
        mwriter.open(moutfile.toStdString(), cv::VideoWriter::fourcc('X', '2', '6', '4'), frame_fps, cv::Size(frame_width, frame_height));
    }

    cv::namedWindow(kWinMain, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::namedWindow(kWinMask, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::namedWindow(kWinDepth, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);

    cv::Mat pe;

    while (cap.read(frame) && run) {
        cv::Mat depFrame, maskFrame;

        tm.start();
        f++;

        if (scale!=1.0 && scale>0.0) {
            cv::resize(frame, frame, cv::Size(), scale, scale);
        }

        if (opt.showdepth && !dnet->empty()) {
            depFrame=depth(*dnet, frame);
            cv::imshow(kWinDepth, visualize_depth(depFrame, dcolor));
        }

        if (opt.waveform) {
            auto w=wf(frame);
            cv::imshow("Waveform", w);
        }

        if (opt.falsecolor) {
            auto f=wf.falseRGBFrame(frame);
            cv::imshow("False Color", f);
        }

        auto df=detect(*cnet, frame, thres, opt.bin);

        for (size_t i=0; i<df.size(); i++) {
            const auto d=df[i];

            cv::Rect dstRect=d.box;
            cv::Rect dstBounds(0, 0, frame.cols-1, frame.rows-1);
            cv::Rect clipped = dstRect & dstBounds;

            if (opt.pred) {
                cv::rectangle(frame, d.box, cv::Scalar(0, 0, 255), 2);
                std::string label = cv::format("%d (%.2f)", d.cls, d.score);
                putText(frame, label, cv::Point(d.box.x, d.box.y), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);

                if (opt.reid) {
                    auto embed=reid(remodels->net(0), frame(clipped));
                    if (!embed.empty()) {
                        //imshow("Embed", visualize_embedding(embed));
                        visualize_embedding(frame, embed, cv::Point(d.box.x, d.box.y));
                        if (!pe.empty()) {
                            float similarity = pe.dot(embed);
                            qDebug() << similarity;
                        }
                        pe=embed;
                    }
                }
            }

            if (!d.mask.empty()) {
                cv::Mat ma=d.mask, o, mfout, cmask;

                // mask black bg
                cv::Mat mf=cv::Mat::zeros(frame.size(), CV_8U);
                // mask position on black background
                auto mroi=mf(clipped);

                if (opt.bin) {
                    cv::Mat binaryMask;
                    cv::threshold(ma, binaryMask, 0.5, 255, cv::THRESH_BINARY);
                    binaryMask.convertTo(binaryMask, CV_8U);

                    if (opt.contour) {
                        cmask=cv::Mat::zeros(binaryMask.size(), CV_8U);
                        std::vector<std::vector<cv::Point> > cvs;
                        cv::findContours(binaryMask, cvs, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

                        for (int ci=0; ci<cvs.size();ci++) {
                            cv::drawContours(cmask, cvs, ci, cv::Scalar(255), -2);
                        }
                        binaryMask=cmask;
                    }

                    if (opt.blur) {
                        cv::blur(binaryMask, binaryMask, cv::Size(9, 9));
                    }
                    cv::resize(binaryMask, binaryMask, d.box.size());
                    binaryMask.copyTo(mroi);
                } else {
                    if (opt.blur) {
                        cv::dilate(ma, ma, cv::Mat());
                        cv::blur(ma, ma, cv::Size(9, 9));
                    }
                    ma.convertTo(ma, CV_8U, 255.0);
                    cv::resize(ma, ma, d.box.size());
                    ma.copyTo(mroi);
                }

                imshow(kWinMask, mf);
                maskFrame=mf;
            }

            if (!d.pose.empty()) {
                visualize_pose(frame, d.pose);
            }
        }

        std::string flabel = cv::format("(FPS: %.1f) (T: %.1f) [%d] (%s)", fps, thres, cneti, cname.c_str());
        putText(frame, flabel, cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 0), 1);

        imshow(kWinMain, frame);

        tm.stop();

        if (f % 16==0) {
            fps=tm.getFPS();
            qDebug() << "FPS: " << fps << tm.getAvgTimeMilli() << frame.size().height << frame.size().width;
        }

        if (writer.isOpened()) {
            writer.write(frame);
        }

        if (dwriter.isOpened() && opt.showdepth && !depFrame.empty()) {
            dwriter.write(visualize_depth(depFrame));
        }

        if (mwriter.isOpened() && !maskFrame.empty()) {
            mwriter.write(maskFrame);
        }

        // xxx, linux ? int key = cv::pollKey();
        int key = cv::waitKey(1);
        switch (key) {
            // 1-4 choose model size
        case '1':
            mbase=0;
            set_current_network(3 * mbase + mindex);
            break;
        case '2':
            mbase=1;
            set_current_network(3 * mbase + mindex);
            break;
        case '3':
            mbase=2;
            set_current_network(3 * mbase + mindex);
            break;
        case '4':
            mbase=3;
            set_current_network(3 * mbase + mindex);
            break;
            // 5-8 choose depth model size
        case '5':
            set_current_depth_network(0);
            break;
        case '6':
            set_current_depth_network(1);
            break;
        case '7':
            set_current_depth_network(2);
            break;
        case '8':
            set_current_depth_network(3);
            break;
            // a,s,d choose the model type (base, pose, seg)
        case 'a':
            mindex=0;
            set_current_network(3 * mbase + mindex);
            break;
        case 's':
            mindex=1;
            set_current_network(3 * mbase + mindex);
            break;
        case 'd':
            mindex=2;
            set_current_network(3 * mbase + mindex);
            break;
            //
        case 'q':
            run=false;
            break;
        case 'b':
            opt.bin=!opt.bin;
            break;
        case 'c':
            opt.contour=!opt.contour;
            break;
        case 'x':
            dcolor=!dcolor;
            break;
        case 'm':
            opt.blur=!opt.blur;
            break;
        case 'p':
            opt.pred=!opt.pred;
            break;
        case 'z':
            opt.showdepth=!opt.showdepth;
            break;
        case 'i':
            opt.reid=!opt.reid;
            break;
        case 'w':
            opt.waveform=!opt.waveform;
            break;
        case 'e':
            opt.falsecolor=!opt.falsecolor;
            break;
        case 'f':
            cv::setWindowProperty(kWinMask, cv::WND_PROP_FULLSCREEN , cv::WINDOW_FULLSCREEN );
            break;
        case 'r':
            cv::setWindowProperty(kWinMask, cv::WND_PROP_FULLSCREEN , cv::WINDOW_NORMAL);
            break;
        case 'g':
            cv::setWindowProperty(kWinMain, cv::WND_PROP_FULLSCREEN , cv::WINDOW_FULLSCREEN );
            break;
        case 't':
            cv::setWindowProperty(kWinMain, cv::WND_PROP_FULLSCREEN , cv::WINDOW_NORMAL);
            break;
        case ' ':
            cv::waitKey(0);
            break;
        case '+':
            thres+=0.01;
            break;
        case '-':
            thres-=0.01;
            break;
        }
    }

    cap.release();
    writer.release();
    cv::destroyAllWindows();

    return 0;
}
