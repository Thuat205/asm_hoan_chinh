import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import numpy as np
# 1. KHÁM PHÁ DỮ LIỆU (Giai đoạn 1 - Mục 1)
df = pd.read_csv(r"D:\data_asm.csv.txt")
df.columns = df.columns.str.strip()
print("===== 1.1. THỐNG KÊ MÔ TẢ =====")
print(df.describe())

print("\n===== 1.2. KIỂM TRA DỮ LIỆU THIẾU & TRÙNG LẶP =====")
print(f"Số lượng ô trống:\n{df.isnull().sum()}") 
print(f"\nSố lượng bản ghi trùng lặp: {df.duplicated().sum()}") 

plt.figure(figsize=(12, 5))
df.hist(bins=20, figsize=(10, 6))
plt.tight_layout()
plt.show()


# 2. XỬ LÝ DỮ LIỆU BẨN (Giai đoạn 1 - Mục 2)
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    df[col] = df[col].astype(float)
    df[col] = df[col].fillna(df[col].mean()) 
cat_cols = df.select_dtypes(include=['object', 'string']).columns
for col in cat_cols:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])
if 'gia_nha' in df.columns:
    df = df[df['gia_nha'] > 0]
if 'so_phong' in df.columns:
    df.loc[df['so_phong'] == 0, 'so_phong'] = df['so_phong'].median()
df = df.drop_duplicates()

print("\n===== DỮ LIỆU SAU KHI LÀM SẠCH (5 dòng đầu) =====")
print(df.head())
df.to_csv(r"D:\cleaned_data.csv", index=False)
print("\n=> Đã lưu file sạch tại D:\cleaned_data.csv")
# Giả sử df là DataFrame chứa dữ liệu nhà đất
# Xử lý Outlier cho cột 'price' (giá nhà)
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# 1. Phát hiện Outlier [cite: 27]
outliers = df[(df['price'] < lower_bound) | (df['price'] > upper_bound)]

# 2. Chiến lược Capping (Giới hạn giá trị cực đại/cực tiểu) [cite: 28]
df['price'] = np.where(df['price'] > upper_bound, upper_bound, 
                       np.where(df['price'] < lower_bound, lower_bound, df['price']))
# 4: 
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Scaling Numerical (Sử dụng Min-Max cho diện tích) [cite: 30]
scaler = MinMaxScaler()
df['area_scaled'] = scaler.fit_transform(df[['area']])

# 2. One-hot encoding cho Categorical (Ví dụ: cột Vị trí/Quận) [cite: 31]
df = pd.get_dummies(df, columns=['location'], prefix='loc')

# 3. TF-IDF cho cột mô tả nhà [cite: 32]
tfidf = TfidfVectorizer(max_features=100)
# Thêm dòng này trước dòng 68
# Kiểm tra nếu thiếu cột description thì tạo mới
if 'description' not in df.columns:
    # Nếu có cột location, ta lấy tạm dữ liệu từ location sang description
    if 'location' in df.columns:
        df['description'] = df['location']
    else:
        df['description'] = "No description"

# Sử dụng đúng cột description để trích xuất đặc trưng
tfidf_matrix = tfidf.fit_transform(df['description'].fillna(''))
# 5:
from sklearn.metrics.pairwise import cosine_similarity

# Tính toán độ tương đồng giữa các vector TF-IDF của mô tả nhà 
similarity_matrix = cosine_similarity(tfidf_matrix)

# Tìm các cặp bản ghi có độ tương đồng > 0.9 (giống nhau 90%)
duplicate_pairs = []
for i in range(len(similarity_matrix)):
    for j in range(i + 1, len(similarity_matrix)):
        if similarity_matrix[i, j] > 0.9:
            duplicate_pairs.append((i, j))

# Gợi ý merge các bản ghi trùng lặp [cite: 34]
print(f"Số cặp bản ghi nghi ngờ trùng lặp: {len(duplicate_pairs)}")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PowerTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ============================================================
# PHẦN 1: TIỀN XỬ LÝ & FEATURE ENGINEERING (GIAI ĐOẠN 2 & HOÀN THIỆN)
# ============================================================
def finalize_processing(df):
    # Tự động chuẩn hóa tên cột để tránh lỗi KeyError
    df.columns = [c.lower().strip() for c in df.columns]
    
    # 1. Xử lý thời gian (Giai đoạn 2.1)
    if 'date' not in df.columns:
        df['date'] = pd.to_datetime('2026-01-01') # Tạo giả định nếu thiếu
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    
    # 2. Tạo Metric & KPI nghiệp vụ (Giai đoạn 2.4)
    if 'price' in df.columns and 'area' in df.columns:
        df['price_per_m2'] = df['price'] / df['area']
        df['log_price_index'] = np.log1p(df['price'])
    
    # 3. Feature Interaction (Giai đoạn Hoàn thiện)
    if 'area' in df.columns and 'rooms' in df.columns:
        df['area_rooms_inter'] = df['area'] * df['rooms']
    
    # 4. Feature từ Text (Giai đoạn 2.1)
    if 'description' in df.columns:
        luxury_words = ['luxury', 'pool', 'modern']
        df['luxury_score'] = df['description'].str.lower().apply(
            lambda x: sum(1 for w in luxury_words if w in str(x))
        )
    else:
        df['luxury_score'] = 0
        df['description'] = ""

    return df

# Áp dụng xử lý
df_final = finalize_processing(df) # Thay 'df' bằng DataFrame hiện tại của bạn

# ============================================================
# PHẦN 2: XÂY DỰNG PIPELINE TỰ ĐỘNG (GIAI ĐOẠN 2.2 & 2.3)
# ============================================================
# Xác định danh sách cột dựa trên dữ liệu thực tế đã chuẩn hóa
num_features = [c for c in ['area', 'rooms', 'area_rooms_inter', 'month', 'luxury_score'] if c in df_final.columns]
cat_features = [c for c in ['location'] if c in df_final.columns]
text_feature = 'description'

# Pipeline tích hợp Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('power', PowerTransformer()) # Giảm skew
        ]), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features), # Xử lý unseen categories
        ('text', TfidfVectorizer(max_features=50), text_feature) # Text embedding
    ])

# Tách dữ liệu Train/Test (70/30)
X = df_final[num_features + cat_features + [text_feature]]
y = np.log1p(df_final['price']) if 'price' in df_final.columns else np.zeros(len(df_final))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Huấn luyện mô hình XGBoost
model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', XGBRegressor(n_estimators=100))
])
model_pipeline.fit(X_train, y_train)

# ============================================================
# PHẦN 3: XUẤT FILE & TRỰC QUAN (CÂU 4 & 5)
# ============================================================
y_pred = model_pipeline.predict(X_test)
print(f"R2 Score: {r2_score(y_test, y_pred)}")

# Sửa lỗi đường dẫn bằng dấu 'r'
output_path = r"D:\cleaned_data_final.csv" 
df_final.to_csv(output_path, index=False)
print(f"\n=> Đã lưu file thành công tại: {output_path}")