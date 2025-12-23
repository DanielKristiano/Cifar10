import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import io

# Konfigurasi halaman
st.set_page_config(
    page_title="CIFAR-10 CNN Classifier",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan yang lebih menarik
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .upload-text {
        text-align: center;
        padding: 20px;
        background: white;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        margin: 20px 0;
    }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin: 10px 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: white;
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    .footer {
        text-align: center;
        padding: 20px;
        background: white;
        border-radius: 10px;
        margin-top: 30px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .info-card {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .warning-card {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Nama kelas CIFAR-10 dengan emoji
class_names = ['✈️ Airplane', '🚗 Automobile', '🦅 Bird', '🐱 Cat', '🦌 Deer', 
               '🐶 Dog', '🐸 Frog', '🐴 Horse', '🚢 Ship', '🚚 Truck']

class_names_simple = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 
                      'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

@st.cache_resource
def load_model():
    """Load model CNN yang sudah dilatih"""
    try:
        model = keras.models.load_model('cifar10_cnn_model.h5')
        return model
    except:
        return None

@st.cache_resource
def create_and_train_model():
    """Membuat dan melatih model CNN sederhana"""
    # Load dataset CIFAR-10
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    
    # Normalisasi data
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # One-hot encoding
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    
    # Definisi arsitektur CNN (sama dengan notebook)
    model = keras.Sequential([
        keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(100, activation='relu'),
        keras.layers.Dense(10, activation='softmax')
    ])
    
    # Kompilasi model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Training model dengan progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    history_data = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}
    
    class CustomCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress = (epoch + 1) / 10
            progress_bar.progress(progress)
            status_text.text(f'Epoch {epoch + 1}/10 - Accuracy: {logs["accuracy"]:.4f} - Val Accuracy: {logs["val_accuracy"]:.4f}')
            
            history_data['accuracy'].append(logs['accuracy'])
            history_data['val_accuracy'].append(logs['val_accuracy'])
            history_data['loss'].append(logs['loss'])
            history_data['val_loss'].append(logs['val_loss'])
    
    model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        verbose=0,
        callbacks=[CustomCallback()]
    )
    
    progress_bar.empty()
    status_text.empty()
    
    # Simpan model
    model.save('cifar10_cnn_model.h5')
    
    # Evaluasi pada test set
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    
    # Hitung confusion matrix dan classification report
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    y_true = np.argmax(y_test, axis=1)
    cm = confusion_matrix(y_true, y_pred)
    cr = classification_report(y_true, y_pred, target_names=class_names_simple, output_dict=True)
    
    return model, history_data, test_loss, test_accuracy, x_test, y_test, cm, cr

def preprocess_image(image):
    """Preprocessing gambar untuk prediksi"""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img = cv2.resize(np.array(image), (32, 32))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    
    return img

def create_prediction_chart(predictions, predicted_class):
    """Membuat chart interaktif untuk prediksi"""
    fig = go.Figure(data=[
        go.Bar(
            x=class_names_simple,
            y=predictions[0] * 100,
            marker_color=['#667eea' if i == predicted_class else '#c3cfe2' for i in range(10)],
            text=[f'{p*100:.1f}%' for p in predictions[0]],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='Distribusi Probabilitas Prediksi',
        xaxis_title='Kelas',
        yaxis_title='Probabilitas (%)',
        plot_bgcolor='white',
        height=400,
        showlegend=False,
        font=dict(size=12)
    )
    
    return fig

def create_training_chart(history):
    """Membuat chart training history"""
    epochs = list(range(1, len(history['accuracy']) + 1))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=epochs, y=history['accuracy'],
        mode='lines+markers',
        name='Training Accuracy',
        line=dict(color='#667eea', width=3),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_accuracy'],
        mode='lines+markers',
        name='Validation Accuracy',
        line=dict(color='#764ba2', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title='Model Accuracy Over Epochs',
        xaxis_title='Epoch',
        yaxis_title='Accuracy',
        plot_bgcolor='white',
        height=400,
        hovermode='x unified'
    )
    
    return fig

def create_loss_chart(history):
    """Membuat chart loss history"""
    epochs = list(range(1, len(history['loss']) + 1))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=epochs, y=history['loss'],
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='#fa709a', width=3),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_loss'],
        mode='lines+markers',
        name='Validation Loss',
        line=dict(color='#fee140', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title='Model Loss Over Epochs',
        xaxis_title='Epoch',
        yaxis_title='Loss',
        plot_bgcolor='white',
        height=400,
        hovermode='x unified'
    )
    
    return fig

def create_confusion_matrix_plot(cm):
    """Membuat visualisasi confusion matrix"""
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=class_names_simple,
        y=class_names_simple,
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 10}
    ))
    
    fig.update_layout(
        title='Confusion Matrix CIFAR-10',
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        height=500,
        width=600
    )
    
    return fig

def main():
    # Header dengan animasi
    st.markdown("<h1 style='text-align: center; font-size: 3.5em;'>🖼️ CIFAR-10 Image Classifier</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: #666;'>Klasifikasi Citra menggunakan Convolutional Neural Network</h3>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar dengan styling
    with st.sidebar:
        st.markdown("## 📊 Dashboard")
        
        # Model status
        model = load_model()
        if model is not None:
            st.success("✅ Model Siap Digunakan")
        else:
            st.error("❌ Model Belum Tersedia")
        
        st.markdown("---")
        
        st.markdown("## 🎯 Kelas Deteksi")
        for name in class_names:
            st.markdown(f"• {name}")
        
        st.markdown("---")
        
        st.markdown("## ⚙️ Pengaturan")
        show_confidence = st.checkbox("📊 Tampilkan Confidence Score", value=True)
        show_top_n = st.slider("🏆 Top N Prediksi", 1, 10, 5)
        show_chart = st.checkbox("📈 Tampilkan Grafik Detail", value=True)
        
        st.markdown("---")
        
        st.markdown("## 📚 Info")
        st.info("💡 **Tips:** Upload gambar dengan resolusi yang baik untuk hasil prediksi optimal!")
        
        st.markdown("---")
        
        current_time = datetime.now().strftime("%H:%M:%S")
        st.markdown(f"🕐 **Waktu:** {current_time}")
    
    # Main content dengan tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🚀 Prediksi", "📖 Dokumentasi", "🎓 Training", "📊 Statistik", "🔬 Analisis Lanjutan"])
    
    with tab1:
        st.markdown("<div class='upload-text'><h2>📤 Upload Gambar untuk Klasifikasi</h2></div>", unsafe_allow_html=True)
        st.write("")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            uploaded_file = st.file_uploader(
                "Drag & Drop atau Browse File",
                type=['png', 'jpg', 'jpeg', 'bmp'],
                help="Pilih gambar dalam format PNG, JPG, JPEG, atau BMP"
            )
        
        if uploaded_file is not None:
            col_img, col_result = st.columns([1, 1])
            
            with col_img:
                st.markdown("### 🖼️ Gambar Original")
                image = Image.open(uploaded_file)
                st.image(image, use_column_width=True, caption="Input Image")
                
                st.markdown(f"""
                <div class='info-card'>
                    <strong>📏 Dimensi:</strong> {image.size[0]} x {image.size[1]} px<br>
                    <strong>🎨 Mode:</strong> {image.mode}<br>
                    <strong>📦 Format:</strong> {image.format}
                </div>
                """, unsafe_allow_html=True)
            
            with col_result:
                model = load_model()
                
                if model is not None:
                    with st.spinner('🔮 Menganalisis gambar...'):
                        processed_img = preprocess_image(image)
                        predictions = model.predict(processed_img, verbose=0)
                        predicted_class = np.argmax(predictions[0])
                        confidence = predictions[0][predicted_class] * 100
                    
                    st.markdown(f"""
                    <div class='prediction-box'>
                        <h2>🎯 Hasil Prediksi</h2>
                        <h1 style='font-size: 2.5em; margin: 20px 0; color: white;'>{class_names[predicted_class]}</h1>
                        <h3>Confidence: {confidence:.2f}%</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if confidence >= 80:
                        st.success(f"✅ Prediksi sangat yakin ({confidence:.2f}%)")
                    elif confidence >= 60:
                        st.info(f"ℹ️ Prediksi cukup yakin ({confidence:.2f}%)")
                    else:
                        st.warning(f"⚠️ Prediksi kurang yakin ({confidence:.2f}%)")
                    
                    st.progress(float(confidence / 100))
                    
                    st.markdown("---")
                    
                    st.markdown(f"### 🏆 Top {show_top_n} Prediksi Teratas")
                    
                    top_indices = np.argsort(predictions[0])[::-1][:show_top_n]
                    
                    for rank, idx in enumerate(top_indices, 1):
                        prob = predictions[0][idx] * 100
                        col_rank, col_name, col_bar = st.columns([0.5, 2, 3])
                        
                        with col_rank:
                            if rank == 1:
                                st.markdown("🥇")
                            elif rank == 2:
                                st.markdown("🥈")
                            elif rank == 3:
                                st.markdown("🥉")
                            else:
                                st.markdown(f"**{rank}**")
                        
                        with col_name:
                            st.markdown(f"**{class_names[idx]}**")
                        
                        with col_bar:
                            st.progress(float(predictions[0][idx]))
                            st.caption(f"{prob:.2f}%")
                    
                    if show_chart:
                        st.markdown("---")
                        st.markdown("### 📊 Analisis Detail Probabilitas")
                        fig = create_prediction_chart(predictions, predicted_class)
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("❌ Model belum tersedia. Silakan latih model terlebih dahulu di tab 'Training'.")
        else:
            st.markdown("""
            <div style='text-align: center; padding: 100px 20px; background: white; border-radius: 10px; margin: 20px 0;'>
                <h2>👆 Upload gambar untuk memulai prediksi</h2>
                <p style='color: #666; font-size: 1.2em;'>Drag & drop file atau klik tombol browse di atas</p>
                <p style='color: #999;'>Format: PNG, JPG, JPEG, BMP</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("## 📖 Dokumentasi Model CNN CIFAR-10")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class='metric-card'>
                <h3>🏗️ Arsitektur Model</h3>
                <div style='text-align: left; margin-top: 15px;'>
                    <p><strong>1.</strong> Conv2D (32 filters, 3x3) + ReLU</p>
                    <p><strong>2.</strong> MaxPooling2D (2x2)</p>
                    <p><strong>3.</strong> Conv2D (64 filters, 3x3) + ReLU</p>
                    <p><strong>4.</strong> MaxPooling2D (2x2)</p>
                    <p><strong>5.</strong> Flatten Layer</p>
                    <p><strong>6.</strong> Dense (100 neurons) + ReLU</p>
                    <p><strong>7.</strong> Output (10 neurons) + Softmax</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class='metric-card'>
                <h3>⚙️ Konfigurasi Training</h3>
                <div style='text-align: left; margin-top: 15px;'>
                    <p><strong>Optimizer:</strong> Adam</p>
                    <p><strong>Loss Function:</strong> Categorical Crossentropy</p>
                    <p><strong>Epochs:</strong> 10</p>
                    <p><strong>Batch Size:</strong> 64</p>
                    <p><strong>Validation Split:</strong> 10%</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class='metric-card'>
                <h3>📊 Performa Model (Hasil Analisis)</h3>
                <div style='text-align: left; margin-top: 15px;'>
                    <p><strong>Training Accuracy:</strong> ~77.85%</p>
                    <p><strong>Validation Accuracy:</strong> ~71.52%</p>
                    <p><strong>Testing Accuracy:</strong> ~70.00%</p>
                    <p><strong>Testing Loss:</strong> 0.9210</p>
                    <p><strong>Total Parameters:</strong> 250,902</p>
                    <p><strong>Trainable Parameters:</strong> 250,902</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class='metric-card'>
                <h3>🎯 Dataset CIFAR-10</h3>
                <div style='text-align: left; margin-top: 15px;'>
                    <p><strong>Total Images:</strong> 60,000</p>
                    <p><strong>Training Set:</strong> 50,000 images</p>
                    <p><strong>Testing Set:</strong> 10,000 images</p>
                    <p><strong>Image Size:</strong> 32×32 pixels (RGB)</p>
                    <p><strong>Number of Classes:</strong> 10</p>
                    <p><strong>Distribution:</strong> Balanced (6,000 per class)</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        <div class='warning-card'>
            <h3>⚠️ Catatan Penting (Dari Analisis)</h3>
            <ul style='text-align: left;'>
                <li>Model menunjukkan <strong>overfitting ringan</strong> pada epoch akhir</li>
                <li>Kesulitan membedakan kelas dengan kemiripan visual tinggi:
                    <ul>
                        <li>🐱 Kucing vs 🐶 Anjing</li>
                        <li>✈️ Pesawat vs 🦅 Burung</li>
                        <li>🦌 Rusa vs 🐴 Kuda</li>
                    </ul>
                </li>
                <li>Resolusi gambar yang rendah (32×32 px) membatasi detail yang dapat dipelajari</li>
                <li>Model bekerja optimal pada gambar dengan objek yang jelas dan centered</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        <div class='info-card'>
            <h3>💡 Rekomendasi Pengembangan</h3>
            <ul style='text-align: left;'>
                <li><strong>Data Augmentation:</strong> Rotasi, flip, zoom untuk meningkatkan variasi data</li>
                <li><strong>Regularization:</strong> Tambahkan Dropout layer untuk mengurangi overfitting</li>
                <li><strong>Transfer Learning:</strong> Gunakan pre-trained model (VGG16, ResNet50)</li>
                <li><strong>Hyperparameter Tuning:</strong> Optimasi learning rate dan batch size</li>
                <li><strong>Ensemble Methods:</strong> Kombinasi beberapa model untuk akurasi lebih tinggi</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown("## 🎓 Training Model CNN")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class='metric-card'>
                <h2>⏱️</h2>
                <h3>Durasi</h3>
                <p>~5-10 menit</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class='metric-card'>
                <h2>🔢</h2>
                <h3>Epochs</h3>
                <p>10 iterations</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class='metric-card'>
                <h2>📦</h2>
                <h3>Batch Size</h3>
                <p>64 samples</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        <div class='info-card'>
            <h3>ℹ️ Informasi Training</h3>
            <p>Proses training akan mengunduh dataset CIFAR-10 (~170 MB) jika belum tersedia.</p>
            <p>Waktu training bervariasi tergantung spesifikasi komputer Anda.</p>
            <p>Disarankan menggunakan GPU untuk mempercepat proses training.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            if st.button("🚀 Mulai Training Model", type="primary", use_container_width=True):
                with st.spinner('⏳ Mempersiapkan dataset dan arsitektur model...'):
                    st.info("📥 Mengunduh dataset CIFAR-10...")
                
                try:
                    result = create_and_train_model()
                    model, history, test_loss, test_accuracy, x_test, y_test, cm, cr = result
                    
                    st.success("✅ Training selesai! Model berhasil disimpan.")
                    
                    # Tampilkan metrics
                    st.markdown("---")
                    st.markdown("### 📊 Hasil Training")
                    
                    col_acc, col_loss = st.columns(2)
                    
                    with col_acc:
                        st.metric(
                            label="Test Accuracy",
                            value=f"{test_accuracy*100:.2f}%",
                            delta=f"{(test_accuracy - history['accuracy'][-1])*100:.2f}%"
                        )
                    
                    with col_loss:
                        st.metric(
                            label="Test Loss",
                            value=f"{test_loss:.4f}",
                            delta=f"{test_loss - history['loss'][-1]:.4f}",
                            delta_color="inverse"
                        )
                    
                    # Visualisasi history
                    st.markdown("---")
                    st.markdown("### 📈 Training History")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig_acc = create_training_chart(history)
                        st.plotly_chart(fig_acc, use_container_width=True)
                    
                    with col2:
                        fig_loss = create_loss_chart(history)
                        st.plotly_chart(fig_loss, use_container_width=True)
                    
                    # Confusion Matrix
                    st.markdown("---")
                    st.markdown("### 🎯 Confusion Matrix")
                    fig_cm = create_confusion_matrix_plot(cm)
                    st.plotly_chart(fig_cm, use_container_width=True)
                    
                    st.markdown("""
                    <div class='info-card'>
                        <p>✅ Model telah disimpan sebagai <strong>'cifar10_cnn_model.h5'</strong></p>
                        <p>Anda sekarang dapat menggunakan tab <strong>'Prediksi'</strong> untuk klasifikasi gambar!</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error during training: {str(e)}")
        
        st.markdown("---")
        
        st.markdown("""
        <div class='warning-card'>
            <h3>⚠️ Catatan</h3>
            <ul style='text-align: left;'>
                <li>Training akan menimpa model yang sudah ada</li>
                <li>Pastikan koneksi internet stabil untuk download dataset</li>
                <li>Jangan tutup browser selama proses training</li>
                <li>Training menggunakan ~2-3 GB RAM</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with tab4:
        st.markdown("## 📊 Statistik dan Analisis")
        
        model = load_model()
        
        if model is not None:
            # Model summary
            st.markdown("### 🔍 Ringkasan Arsitektur Model")
            
            summary_string = []
            model.summary(print_fn=lambda x: summary_string.append(x))
            summary = '\n'.join(summary_string)
            
            st.code(summary, language='text')
            
            st.markdown("---")
            
            # Statistik parameter
            st.markdown("### 📏 Statistik Parameter")
            
            total_params = model.count_params()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown("""
                <div class='metric-card'>
                    <h2>📊</h2>
                    <h4>Total Layers</h4>
                    <h2>{}</h2>
                </div>
                """.format(len(model.layers)), unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div class='metric-card'>
                    <h2>🔢</h2>
                    <h4>Parameters</h4>
                    <h2>{:,}</h2>
                </div>
                """.format(total_params), unsafe_allow_html=True)
            
            with col3:
                st.markdown("""
                <div class='metric-card'>
                    <h2>🔥</h2>
                    <h4>Input Shape</h4>
                    <h2>32×32×3</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown("""
                <div class='metric-card'>
                    <h2>🔤</h2>
                    <h4>Output Classes</h4>
                    <h2>10</h2>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Informasi dataset
            st.markdown("### 📚 Informasi Dataset CIFAR-10")
            
            dataset_info = {
                'Kelas': class_names_simple,
                'Jumlah Training': [5000] * 10,
                'Jumlah Testing': [1000] * 10,
                'Total per Kelas': [6000] * 10
            }
            
            st.dataframe(dataset_info, use_container_width=True)
            
        else:
            st.markdown("""
            <div class='warning-card'>
                <h3>⚠️ Model Belum Tersedia</h3>
                <p>Silakan latih model terlebih dahulu di tab <strong>'Training'</strong> untuk melihat statistik lengkap.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab5:
        st.markdown("## 🔬 Analisis Lanjutan")
        
        st.markdown("""
        <div class='info-card'>
            <h3>📋 Fitur Analisis Lanjutan</h3>
            <p>Tab ini menyediakan analisis mendalam dari hasil training model, termasuk:</p>
            <ul style='text-align: left;'>
                <li><strong>Classification Report:</strong> Precision, Recall, F1-Score per kelas</li>
                <li><strong>Confusion Matrix:</strong> Visualisasi kesalahan prediksi antar kelas</li>
                <li><strong>Misclassified Images:</strong> Contoh gambar yang salah diprediksi</li>
                <li><strong>Per-Class Performance:</strong> Analisis performa setiap kelas</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Cek apakah ada model dan data evaluasi tersimpan
        model = load_model()
        
        if model is not None:
            st.markdown("### 📊 Evaluasi Model pada Test Set")
            
            # Load test data
            with st.spinner("⏳ Memuat data test dan melakukan evaluasi..."):
                (_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
                x_test = x_test.astype('float32') / 255.0
                
                # Prediksi
                y_pred_proba = model.predict(x_test, verbose=0)
                y_pred = np.argmax(y_pred_proba, axis=1)
                y_true = y_test.flatten()
                
                # Confusion Matrix
                cm = confusion_matrix(y_true, y_pred)
                
                # Classification Report
                cr = classification_report(y_true, y_pred, target_names=class_names_simple, output_dict=True)
            
            st.success("✅ Evaluasi selesai!")
            
            # Tampilkan Confusion Matrix
            st.markdown("### 🎯 Confusion Matrix")
            st.markdown("""
            <div class='info-card'>
                <p><strong>Interpretasi:</strong> Confusion matrix menunjukkan bagaimana model mengklasifikasikan setiap kelas. 
                Diagonal menunjukkan prediksi yang benar, sementara off-diagonal menunjukkan kesalahan klasifikasi.</p>
            </div>
            """, unsafe_allow_html=True)
            
            fig_cm = create_confusion_matrix_plot(cm)
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Analisis confusion matrix
            st.markdown("#### 🔍 Analisis Kesalahan Klasifikasi")
            
            # Cari pasangan kelas dengan kesalahan terbanyak
            cm_copy = cm.copy()
            np.fill_diagonal(cm_copy, 0)
            max_error_idx = np.unravel_index(np.argmax(cm_copy), cm_copy.shape)
            max_error_count = cm_copy[max_error_idx]
            
            st.markdown(f"""
            <div class='warning-card'>
                <p><strong>Kesalahan Terbanyak:</strong> Model sering salah mengklasifikasikan 
                <strong>{class_names_simple[max_error_idx[0]]}</strong> sebagai 
                <strong>{class_names_simple[max_error_idx[1]]}</strong> 
                ({max_error_count} kali dari {len(y_test)} gambar)</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Classification Report
            st.markdown("### 📈 Classification Report")
            
            # Buat dataframe untuk classification report
            cr_df = {
                'Class': [],
                'Precision': [],
                'Recall': [],
                'F1-Score': [],
                'Support': []
            }
            
            for class_name in class_names_simple:
                if class_name in cr:
                    cr_df['Class'].append(class_name)
                    cr_df['Precision'].append(f"{cr[class_name]['precision']:.3f}")
                    cr_df['Recall'].append(f"{cr[class_name]['recall']:.3f}")
                    cr_df['F1-Score'].append(f"{cr[class_name]['f1-score']:.3f}")
                    cr_df['Support'].append(cr[class_name]['support'])
            
            st.dataframe(cr_df, use_container_width=True)
            
            # Tampilkan overall metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    label="Overall Accuracy",
                    value=f"{cr['accuracy']*100:.2f}%"
                )
            
            with col2:
                st.metric(
                    label="Macro Avg F1-Score",
                    value=f"{cr['macro avg']['f1-score']:.3f}"
                )
            
            with col3:
                st.metric(
                    label="Weighted Avg F1-Score",
                    value=f"{cr['weighted avg']['f1-score']:.3f}"
                )
            
            st.markdown("---")
            
            # Visualisasi per-class performance
            st.markdown("### 📊 Performa Per Kelas")
            
            precision_values = [cr[cn]['precision'] for cn in class_names_simple if cn in cr]
            recall_values = [cr[cn]['recall'] for cn in class_names_simple if cn in cr]
            f1_values = [cr[cn]['f1-score'] for cn in class_names_simple if cn in cr]
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=class_names_simple,
                y=precision_values,
                name='Precision',
                marker_color='#667eea'
            ))
            
            fig.add_trace(go.Bar(
                x=class_names_simple,
                y=recall_values,
                name='Recall',
                marker_color='#764ba2'
            ))
            
            fig.add_trace(go.Bar(
                x=class_names_simple,
                y=f1_values,
                name='F1-Score',
                marker_color='#84fab0'
            ))
            
            fig.update_layout(
                title='Precision, Recall, dan F1-Score per Kelas',
                xaxis_title='Kelas',
                yaxis_title='Score',
                barmode='group',
                height=500,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Contoh gambar yang salah diprediksi
            st.markdown("### 🔴 Contoh Gambar yang Salah Diprediksi")
            
            misclassified_idx = np.where(y_pred != y_true)[0]
            
            if len(misclassified_idx) > 0:
                num_examples = st.slider("Jumlah contoh yang ditampilkan:", 5, 20, 10)
                
                cols = st.columns(5)
                for i, idx in enumerate(misclassified_idx[:num_examples]):
                    col_idx = i % 5
                    with cols[col_idx]:
                        # Denormalisasi gambar untuk tampilan
                        img_display = x_test[idx]
                        
                        st.image(img_display, use_column_width=True)
                        st.caption(f"**True:** {class_names_simple[y_true[idx]]}")
                        st.caption(f"**Pred:** {class_names_simple[y_pred[idx]]}")
                        st.caption(f"**Conf:** {y_pred_proba[idx][y_pred[idx]]*100:.1f}%")
                
                st.markdown("""
                <div class='info-card'>
                    <p><strong>💡 Insight:</strong> Kesalahan prediksi sering terjadi pada kelas dengan kemiripan visual tinggi 
                    (misalnya Cat vs Dog, Airplane vs Bird). Hal ini wajar mengingat resolusi gambar yang sangat kecil (32x32 px).</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success("🎉 Tidak ada kesalahan prediksi! (Sangat tidak mungkin, cek kembali kode)")
            
            st.markdown("---")
            
            # Kesimpulan analisis
            st.markdown("### 📝 Kesimpulan Analisis")
            
            # Cari kelas dengan performa terbaik dan terburuk
            best_class_idx = np.argmax(f1_values)
            worst_class_idx = np.argmin(f1_values)
            
            st.markdown(f"""
            <div class='info-card'>
                <h4>✅ Performa Terbaik</h4>
                <p><strong>{class_names_simple[best_class_idx]}</strong> dengan F1-Score: {f1_values[best_class_idx]:.3f}</p>
                <p>Precision: {precision_values[best_class_idx]:.3f} | Recall: {recall_values[best_class_idx]:.3f}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class='warning-card'>
                <h4>⚠️ Performa Terburuk</h4>
                <p><strong>{class_names_simple[worst_class_idx]}</strong> dengan F1-Score: {f1_values[worst_class_idx]:.3f}</p>
                <p>Precision: {precision_values[worst_class_idx]:.3f} | Recall: {recall_values[worst_class_idx]:.3f}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Rekomendasi berdasarkan analisis
            st.markdown("""
            <div class='info-card'>
                <h4>🎯 Rekomendasi Berdasarkan Analisis:</h4>
                <ol style='text-align: left;'>
                    <li><strong>Data Augmentation:</strong> Tambahkan rotasi, flipping, dan zooming untuk meningkatkan variasi data training</li>
                    <li><strong>Class Balancing:</strong> Fokus pada kelas dengan performa rendah dengan memberikan bobot lebih tinggi saat training</li>
                    <li><strong>Model Complexity:</strong> Pertimbangkan menambah layer atau menggunakan arsitektur yang lebih dalam</li>
                    <li><strong>Transfer Learning:</strong> Gunakan pre-trained model seperti VGG16 atau ResNet untuk feature extraction</li>
                    <li><strong>Ensemble Methods:</strong> Kombinasikan beberapa model untuk meningkatkan akurasi overall</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
            
        else:
            st.markdown("""
            <div class='warning-card'>
                <h3>⚠️ Model Belum Tersedia</h3>
                <p>Silakan latih model terlebih dahulu di tab <strong>'Training'</strong> untuk melihat analisis lengkap.</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class='footer'>
        <h3 style='color: #667eea;'>Tugas Besar Big Data - Klasifikasi Citra CIFAR-10</h3>
        <p style='font-size: 1.1em; margin: 10px 0;'>
            <strong>👨‍💻 Dibuat oleh:</strong><br>
            Daniel Kristiano Dali (202210715046) & Mega Gloria (202210715173)
        </p>
        <p style='color: #666;'>
            Program Studi Informatika<br>
            Fakultas Ilmu Komputer<br>
            Universitas Bhayangkara Jakarta Raya<br>
            <strong>2025</strong>
        </p>
        <p style='margin-top: 15px; color: #999;'>
            Powered by TensorFlow & Streamlit 🚀
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()