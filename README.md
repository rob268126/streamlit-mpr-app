# MPR 3D Medical Image Viewer + AI Anomaly Detection

Streamlit app: xem phim CT/MRI 3D, load model AI, phát hiện và tô màu vùng bất thường

## Cài đặt và sử dụng
### Cài đặt và chạy project
```bash
pip install -r requirements.txt
streamlit run app.py
```
Truy cập http://localhost:8501/
### Các chức năng cơ bản
#### MPR Viewer (xoay phim)
- Xem 3 mặt phẳng: Axial / Coronal / Sagittal
- Chọn slice index
- Xoay thủ công trên 3 trục (X/Y/Z) bằng slider -> mô phỏng hành động bác sĩ xoay
- Overlay Grad-CAM heatmap khi đã inference

#### AI Inference + Grad-CAM
- Load model weights .pth (đã chạy notebook)
- Chạy inference trên volume đã upload
- Grad-CAM highlight vùng model tập trung
- Hiển thị 3 mặt phẳng MPR có tô màu

#### Rotation TTA Analysis
- Advanced MPR TTA: 8 góc xoay (0 độ, 90 độ Axial/Coronal/Sagittal + oblique views)
- Xoay thật sự bằng scipy.ndimage.rotate (interpolate, không chỉ rot90)
- Bar chart xác suất từng góc → giúp phát hiện bất thường ở góc nhìn cụ thể
- Cảnh báo khi std cao (model không nhất quán)

### 3D Volume View
- 3D isosurface viewer bằng Plotly (kéo chuột xoay tự do)
- CT volume + Grad-CAM anomaly overlay màu đỏ-vàng
- Slider điều chỉnh ngưỡng hiển thị
- Histogram phân phối CAM score

## Các file liên quan
Githun: https://github.com/rob268126/streamlit-mpr-app/   
Bộ dataset: https://www.kaggle.com/datasets/ahanafabidsazid/3d-cat-images   
Notebook: https://drive.google.com/file/d/1HgkQxW3sVNPvsPIXMGoMMBwD2H3uHymT/view?usp=sharing  
Link Demo (Streamlit): https://3dmrimpr.streamlit.app/   


## Ý tưởng thử nghiệm
Trong thực tế, các bác sĩ không chỉ nhìn một lát cắt (slice) đơn lẻ mà liên tục cuộn chuột qua lại, xoay góc nhìn giữa các mặt phẳng Axial (ngang), Sagittal (dọc giữa) và Coronal (trán) để định hình và tìm tổn thương trong không gian 3D. Ý tưởng trung tâm là mô phỏng cách bác sĩ chẩn đoán hình ảnh xoay đa mặt phẳng để quan sát tổn thương từ nhiều góc nhìn khác nhau, đồng thời tận dụng mối liên hệ giữa các slices có chứa dấu hiệu bất thường.

Khai thác dữ liệu ảnh y tế thể tích 3D gốc như DICOM/NIfTI để tận dụng toàn bộ thông tin từ nhiều slices thay vì chỉ xử lý 2D. Định dạng này lưu trữ trọn vẹn ma trận không gian thể tích và các thông số khoảng cách vật lý (spacing), giúp mô hình AI giữ được liên kết giải phẫu thay vì cắt rời thành các ảnh 2D riêng biệt.

Tận dụng dữ liệu MRI/CT 3D, tiền xử lý như cách một bác sĩ thực hiện đọc phim để tìm ra bất thường và chẩn đoán bệnh (quan trọng nhất là ý tưởng xoay phim hiệu quả để tìm ra được bất thường) 

## Checklist thực hiện
## Một vài điểm cần cải thiện, đang thực hiện

- **Task chỉ đang phân loại bất thường**: Phân loại patch có/không có artery, không phải bệnh lý -> 
- **Positive bias**: 60% patch được center vào vùng label > 0 → model học vị trí, không học feature
- **Volume label**: `max()` -> gần như mọi volume coronary CT đều positive
- **TTA rot90**: Chỉ 4 góc discrete, không bao phủ hết không gian xoay

## Một vài ý tưởng cải thiện
- [ ] Self-Supervised Learning
    - "Xoay ảnh ẩn danh": Cắt ngẫu nhiên các khối (patches) 3D từ file DICOM, tự động xoay chúng theo các góc ngẫu nhiên. Nhiệm vụ của AI là dự đoán khối đó đã bị xoay bao nhiêu độ để trở về hướng giải phẫu chuẩn.
    - "Khôi phục lát cắt": Giấu đi một vài slices hoặc làm mờ một vùng thể tích 3D, bắt AI phải tự điền vào chỗ trống dựa trên các lát cắt xung quanh.
- [ ] Weakly-Supervised Learning (gán nhãn yếu):
    - "Nhãn cấp độ bệnh nhân" (Patient-level label): Bác sĩ chỉ cần tích chọn "Có u" hoặc "Không u" cho toàn bộ ca chụp (file 3D) -> Multiple Instance Learning - MIL quét qua các mặt phẳng, tự động trọng số hóa để tìm ra tập hợp các lát cắt chứa "bằng chứng" dẫn đến kết luận của bác sĩ (dùng bản đồ nhiệt (như Grad-CAM 3D) để hiển thị góc xoay và lát cắt chứa tổn thương cho bác sĩ xem lại)
- [ ] Tận dụng văn bản từ báo cáo y tế (CLIP for 3D) 
    - Sử dụng mô hình Multimodal để học cách liên kết không gian thể tích 3D với các từ khóa trong báo cáo (vd "tổn thương dạng nốt thùy trên phổi phải", "xuất huyết não vùng thái dương").
- [ ] Sử dụng Active Learning
    - Cho mô hình chạy thử trên bộ dữ liệu chưa gán nhãn trước sau đó để mô hình tự lọc ra những ca chụp mà nó "phân vân" nhất (độ tự tin thấp nhất) và chuyển riêng những ca đó nhờ bác sĩ dán nhãn
- [ ] Kết hợp thêm, bổ sung thêm các bộ dataset khác (Ngoài Kaggle)
- [ ] Thử dùng segmentation task thay cho classification
- [ ] Negative sampling: patch từ volume khỏe mạnh
- [ ] Focal Loss + class weighting
- [ ] Advanced TTA với scipy rotate
- [ ] Cross-validation thay single split
- [ ] Cải thiện Xoay phim hiệu quả hơn
    - Tối ưu góc xoay hoặc mô phỏng hướng nhìn động có thể áp dụng cơ chế học tăng cường (Reinforcement Learning) hoặc mạng chú ý (Attention Mechanism) để tự động tìm ra "góc nhìn chuẩn" chứa tổn thương rõ nhất
