cd model
# cfg ve names dosyaları (AlexeyAB darknet reposundan)
curl -L -o yolov3.cfg https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov3.cfg
curl -L -o coco.names https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names

# ağırlıklar (orijinal pjreddie sunucusu veya bir mirror)
curl -L -o yolov3.weights https://pjreddie.com/media/files/yolov3.weights
