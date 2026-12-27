import heapq
import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from skimage.exposure import match_histograms

st.set_page_config(page_title="Pengolahan Citra", layout="wide")
st.title("Aplikasi Pengolahan Citra")


def baca(f):
    return cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def tampil(kolom, citra, judul):
    # Citra abu-abu (2 dimensi) tidak boleh memakai channels="BGR"
    kolom.image(citra, caption=judul, channels="RGB" if citra.ndim == 2 else "BGR")


def bandingkan(*daftar):
    for kolom, (judul, citra) in zip(st.columns(len(daftar)), daftar):
        tampil(kolom, citra, judul)


def histogram(citra, judul, normal=False):
    fig, ax = plt.subplots(figsize=(5, 3))
    warna = ["black"] if citra.ndim == 2 else ["blue", "green", "red"]
    for i, w in enumerate(warna):
        h = cv2.calcHist([citra], [i], None, [256], [0, 256]).ravel()
        ax.plot(h / h.sum() if normal else h, color=w)
    ax.set_title(judul)
    ax.set_xlabel("Intensitas")
    ax.set_ylabel("Probabilitas" if normal else "Jumlah piksel")
    st.pyplot(fig)
    plt.close(fig)


def bit_huffman(data):
    # Total bit Huffman = jumlah semua bobot hasil penggabungan pohon
    antrean = [int(n) for n in np.bincount(data, minlength=256) if n]
    if len(antrean) == 1:
        return antrean[0]
    heapq.heapify(antrean)
    total = 0
    while len(antrean) > 1:
        gabung = heapq.heappop(antrean) + heapq.heappop(antrean)
        total += gabung
        heapq.heappush(antrean, gabung)
    return total


def byte_rle(data):
    # Setiap deret disimpan 2 byte (nilai, panjang), panjang maksimal 255
    batas = np.flatnonzero(np.diff(data)) + 1
    panjang = np.diff(np.concatenate(([0], batas, [data.size])))
    return int(np.sum((panjang + 254) // 255)) * 2


file = st.sidebar.file_uploader("Citra utama", type=["jpg", "jpeg", "png"])
if not file:
    st.info("Unggah citra di panel kiri untuk mulai.")
    st.stop()
img = baca(file)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
tinggi, lebar = gray.shape

menu = st.sidebar.selectbox("Menu", [
    "Konversi warna", "Operasi aritmetika", "Operasi logika", "Operasi intensitas",
    "Thresholding", "Histogram", "Transformasi geometri", "Penapisan spasial",
    "Pemampatan citra"])

if menu == "Konversi warna":
    jenis = st.selectbox("Konversi", ["Grayscale", "Biner", "HSV", "YCbCr"])
    if jenis == "Grayscale":
        bandingkan(("Asli", img), ("Grayscale", gray))
    elif jenis == "Biner":
        t = st.slider("Ambang", 0, 255, 127)
        bandingkan(("Asli", img), ("Biner", cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)[1]))
    elif jenis == "HSV":
        h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        bandingkan(("Asli", img), ("Hue", h), ("Saturation", s), ("Value", v))
    else:
        y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
        bandingkan(("Asli", img), ("Y", y), ("Cb", cb), ("Cr", cr))

elif menu in ("Operasi aritmetika", "Operasi logika"):
    aritmetika = menu == "Operasi aritmetika"
    daftar = ({"Penjumlahan": cv2.add, "Pengurangan": cv2.subtract,
               "Perkalian": lambda a, b: cv2.multiply(a, b, scale=1 / 255),
               "Pembagian": lambda a, b: cv2.divide(a, b, scale=255)}
              if aritmetika else
              {"AND": cv2.bitwise_and, "OR": cv2.bitwise_or,
               "XOR": cv2.bitwise_xor, "NOT": None})
    op = st.selectbox("Operasi", list(daftar))
    if op == "NOT":
        bandingkan(("Asli", img), ("NOT", cv2.bitwise_not(img)))
    else:
        file2 = st.file_uploader("Citra kedua", type=["jpg", "jpeg", "png"])
        if file2:
            img2 = cv2.resize(baca(file2), (lebar, tinggi))
            bandingkan(("Citra 1", img), ("Citra 2", img2), (op, daftar[op](img, img2)))

elif menu == "Operasi intensitas":
    op = st.selectbox("Operasi", ["Brightness", "Contrast", "Image negative"])
    if op == "Brightness":
        b = st.slider("Nilai kecerahan", -255, 255, 50)
        hasil = np.clip(img.astype(np.int16) + b, 0, 255).astype(np.uint8)
    elif op == "Contrast":
        a = st.slider("Faktor kontras", 0.1, 3.0, 1.5)
        hasil = np.clip((img.astype(np.float32) - 128) * a + 128, 0, 255).astype(np.uint8)
    else:
        hasil = 255 - img
    bandingkan(("Asli", img), (op, hasil))

elif menu == "Thresholding":
    op = st.selectbox("Metode", ["Global", "Adaptive"])
    if op == "Global":
        t = st.slider("Ambang", 0, 255, 127)
        hasil = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)[1]
    else:
        blok = st.slider("Ukuran blok", 3, 51, 11, step=2)
        c = st.slider("Konstanta C", -20, 20, 2)
        hasil = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, blok, c)
    bandingkan(("Grayscale", gray), (op, hasil))

elif menu == "Histogram":
    op = st.selectbox("Jenis", ["Grayscale", "RGB", "Normalisasi", "Stretching", "Matching"])
    if op == "Grayscale":
        bandingkan(("Grayscale", gray))
        histogram(gray, "Histogram grayscale")
    elif op == "RGB":
        bandingkan(("Asli", img))
        histogram(img, "Histogram RGB")
    elif op == "Normalisasi":
        histogram(gray, "Histogram ternormalisasi", normal=True)
    else:
        hasil = None
        if op == "Stretching":
            hasil = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        else:
            ref = st.file_uploader("Citra referensi", type=["jpg", "jpeg", "png"])
            if ref:
                acuan = cv2.cvtColor(baca(ref), cv2.COLOR_BGR2GRAY)
                hasil = np.clip(match_histograms(gray, acuan), 0, 255).astype(np.uint8)
                bandingkan(("Referensi", acuan))
                histogram(acuan, "Histogram referensi")
        if hasil is not None:
            bandingkan(("Sebelum", gray), ("Sesudah", hasil))
            histogram(gray, "Sebelum")
            histogram(hasil, "Sesudah")

elif menu == "Transformasi geometri":
    op = st.selectbox("Transformasi", ["Translasi", "Rotasi", "Scaling", "Flipping"])
    if op == "Translasi":
        tx = st.slider("Geser X", -lebar, lebar, 50)
        ty = st.slider("Geser Y", -tinggi, tinggi, 50)
        hasil = cv2.warpAffine(img, np.float32([[1, 0, tx], [0, 1, ty]]), (lebar, tinggi))
    elif op == "Rotasi":
        sudut = st.slider("Sudut (derajat)", -180, 180, 45)
        m = cv2.getRotationMatrix2D((lebar / 2, tinggi / 2), sudut, 1)
        hasil = cv2.warpAffine(img, m, (lebar, tinggi))
    elif op == "Scaling":
        s = st.slider("Skala", 0.1, 3.0, 0.5)
        hasil = cv2.resize(img, None, fx=s, fy=s)
    else:
        arah = st.radio("Arah", ["Horizontal", "Vertikal", "Keduanya"])
        hasil = cv2.flip(img, {"Horizontal": 1, "Vertikal": 0, "Keduanya": -1}[arah])
    st.image(img, caption=f"Asli {lebar} x {tinggi}", channels="BGR")
    st.image(hasil, caption=f"{op} {hasil.shape[1]} x {hasil.shape[0]}", channels="BGR")

elif menu == "Penapisan spasial":
    op = st.selectbox("Filter", ["Gaussian (low-pass)", "Sharpening (high-pass)"])
    if op.startswith("Gaussian"):
        k = st.slider("Ukuran kernel", 3, 31, 5, step=2)
        sigma = st.slider("Sigma", 0.1, 10.0, 1.5)
        hasil = cv2.GaussianBlur(img, (k, k), sigma)
    else:
        a = st.slider("Kekuatan", 0.5, 3.0, 1.0)
        kernel = np.array([[0, -a, 0], [-a, 1 + 4 * a, -a], [0, -a, 0]])
        st.write("Kernel:", kernel)
        hasil = cv2.filter2D(img, -1, kernel)
    bandingkan(("Asli", img), (op, hasil))

else:
    data = gray.ravel()
    rle, huffman = byte_rle(data), (bit_huffman(data) + 7) // 8
    bandingkan(("Citra grayscale (lossless, tidak berubah)", gray))
    st.table({"Metode": ["Tanpa kompresi", "Run-Length Encoding", "Huffman"],
              "Ukuran (byte)": [data.size, rle, huffman],
              "Rasio kompresi": [1.0, round(data.size / rle, 2), round(data.size / huffman, 2)]})
    st.caption("Ukuran Huffman belum termasuk tabel kode.")