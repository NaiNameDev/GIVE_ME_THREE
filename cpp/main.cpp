// OpenCV 5 совместимая версия: FaceDetectorYN (YuNet) вместо CascadeClassifier
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

using namespace cv;
using namespace cv::dnn;

struct Meta {
    int img_size = 224;
    std::vector<std::string> classes = {"mask","no_mask"};
    std::vector<float> mean = {0.485f,0.456f,0.406f};
    std::vector<float> std_ = {0.229f,0.224f,0.225f};
};

static Meta loadMeta(const std::string& path) {
    Meta m;
    std::ifstream f(path);
    if (!f.is_open()) return m;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto p = s.find("\"img_size\""); if (p!=std::string::npos) m.img_size = std::stoi(s.substr(s.find(':',p)+1));
    auto pc = s.find("\"classes\"");
    if (pc != std::string::npos) {
        auto lb=s.find('[',pc), rb=s.find(']',lb);
        std::string body=s.substr(lb+1,rb-lb-1);
        std::vector<std::string> out; size_t i=0;
        while((i=body.find('"',i))!=std::string::npos){
            auto j=body.find('"',i+1); out.push_back(body.substr(i+1,j-i-1)); i=j+1;
        }
        if(!out.empty()) m.classes=out;
    }
    return m;
}

int main(int argc, char** argv) {
    std::string model_path = argc>1 ? argv[1] : "models/model.onnx";
    std::string meta_path  = argc>2 ? argv[2] : "models/meta.json";
    std::string yunet_path = "models/face_detection_yunet_2023mar.onnx";

    Meta meta = loadMeta(meta_path);
    std::cout << "Classes:"; for(auto&c:meta.classes) std::cout<<" "<<c;
    std::cout << " | input=" << meta.img_size << "x" << meta.img_size << "\n";

    // ---------- YuNet детектор (замена CascadeClassifier) ----------
    Ptr<FaceDetectorYN> detector = FaceDetectorYN::create(
        yunet_path, "", Size(320,320), 0.9f, 0.3f, 5000);
    if (detector.empty()) {
        std::cerr << "YuNet model not found: " << yunet_path << "\n";
        return -1;
    }

    Net net = readNetFromONNX(model_path);
    VideoCapture cap(0);
    if (!cap.isOpened()) { std::cerr << "Camera failed\n"; return -1; }

    bool recording = false;
    VideoWriter rec_writer;
    Mat frame;

    while (cap.read(frame)) {
        // YuNet принимает BGR напрямую, серое изображение не нужно
        detector->setInputSize(frame.size());
        Mat faces;
        detector->detect(frame, faces);

        for (int i = 0; i < faces.rows; ++i) {
            int x = (int)faces.at<float>(i,0);
            int y = (int)faces.at<float>(i,1);
            int w = (int)faces.at<float>(i,2);
            int h = (int)faces.at<float>(i,3);
            Rect f(x, y, w, h);

            // Защита границ
            Rect safe = f & Rect(0,0,frame.cols,frame.rows);
            if (safe.width<=8 || safe.height<=8) continue;

            Mat roi = frame(safe);

            // Нормализация как при обучении
            Mat roi_f; roi.convertTo(roi_f, CV_32F, 1.0/255.0);
            cvtColor(roi_f, roi_f, COLOR_BGR2RGB);
            resize(roi_f, roi_f, Size(meta.img_size, meta.img_size));
            std::vector<Mat> ch(3); split(roi_f, ch);
            for(int c=0;c<3;++c) ch[c]=(ch[c]-meta.mean[c])/meta.std_[c];
            Mat norm; merge(ch,norm);
            Mat blob = blobFromImage(norm, 1.0, Size(meta.img_size,meta.img_size),
                                     Scalar(), false, false, CV_32F);
            net.setInput(blob);
            Mat prob = net.forward();

            double conf; Point p;
            minMaxLoc(prob.reshape(1,1), nullptr, &conf, nullptr, &p);
            std::string label = (p.x<(int)meta.classes.size()) ? meta.classes[p.x] : "?";

            rectangle(frame, safe, Scalar(0,255,0), 2);
            std::string txt = label + " " + format("%.2f", conf);
            int base; Size ts = getTextSize(txt, FONT_HERSHEY_SIMPLEX, 0.8, 2, &base);
            Point org(safe.x, std::max(safe.y-6, ts.height+4));
            rectangle(frame, Rect(org.x, org.y-ts.height-4, ts.width+6, ts.height+8), Scalar(0,0,0), FILLED);
            putText(frame, txt, org, FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,255,0), 2);

            if (recording) {
                if(!rec_writer.isOpened())
                    rec_writer.open("demo/roi.avi", VideoWriter::fourcc('M','J','P','G'),
                                    20, Size(meta.img_size,meta.img_size));
                Mat rs; resize(roi, rs, Size(meta.img_size,meta.img_size));
                if(rec_writer.isOpened()) rec_writer.write(rs);
            }
        }

        if (recording) {
            rectangle(frame, Rect(10, frame.rows-40, 120, 30), Scalar(0,0,255), FILLED);
            putText(frame, "REC", Point(20, frame.rows-18), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255,255,255), 2);
        }

        imshow("Two-Stage Detector", frame);
        int key = waitKey(1) & 0xFF;
        if (key == 27) break;
        if (key == 'r' || key == 'R') {
            recording = !recording;
            if(!recording && rec_writer.isOpened()) rec_writer.release();
        }
    }
    if(rec_writer.isOpened()) rec_writer.release();
    return 0;
}
