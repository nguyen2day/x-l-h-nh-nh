"""
DO AN: LAM SAC NET ANH BANG BO LOC THONG CAO TRONG MIEN TAN SO
- Butterworth High-Pass Filter (FFT 2D)
- Laplacian sharpening
- Khao sat D0 va n
- Danh gia Gradient Sobel va do lech chuan sigma tren vung ROI trung tam
- Xuat bang so lieu CSV va bieu do PNG

Cai dat:
    pip install numpy opencv-python matplotlib

Chay:
    python lam_sac_net_anh_gui.py
"""

import csv
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class UngDungLamSacNetAnh:
    def __init__(self, root):
        self.root = root
        self.root.title("Làm sắc nét ảnh - Butterworth và Laplacian")
        self.root.geometry("1250x820")
        self.root.minsize(1000, 700)

        self.anh_goc = None
        self.duong_dan_anh = None
        self.anh_ket_qua = None
        self.ket_qua_khao_sat = []

        self.d0_var = tk.StringVar(value="40")
        self.bac_var = tk.StringVar(value="2")
        self.k_var = tk.StringVar(value="1.0")
        self.lambda_var = tk.StringVar(value="1.0")
        self.trang_thai_var = tk.StringVar(value="Chưa chọn ảnh.")

        self._tao_giao_dien()

    # ------------------------------------------------------------------
    # GIAO DIEN
    # ------------------------------------------------------------------
    def _tao_giao_dien(self):
        khung_tren = ttk.Frame(self.root, padding=10)
        khung_tren.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(khung_tren, text="Chọn ảnh", command=self.chon_anh).pack(side=tk.LEFT, padx=4)
        ttk.Button(khung_tren, text="Làm sắc nét Butterworth", command=self.ap_dung_butterworth).pack(side=tk.LEFT, padx=4)
        ttk.Button(khung_tren, text="Làm sắc nét Laplacian", command=self.ap_dung_laplacian).pack(side=tk.LEFT, padx=4)
        ttk.Button(khung_tren, text="Khảo sát tự động D0 và n", command=self.khao_sat_tu_dong).pack(side=tk.LEFT, padx=4)
        ttk.Button(khung_tren, text="Xuất CSV", command=self.xuat_csv).pack(side=tk.LEFT, padx=4)
        ttk.Button(khung_tren, text="Lưu biểu đồ", command=self.luu_bieu_do).pack(side=tk.LEFT, padx=4)

        khung_tham_so = ttk.LabelFrame(self.root, text="Tham số xử lý", padding=10)
        khung_tham_so.pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)

        self._o_nhap(khung_tham_so, "D0 (tần số cắt):", self.d0_var, 0)
        self._o_nhap(khung_tham_so, "n (bậc lọc):", self.bac_var, 1)
        self._o_nhap(khung_tham_so, "k (tăng cường):", self.k_var, 2)
        self._o_nhap(khung_tham_so, "λ (Laplacian):", self.lambda_var, 3)

        ttk.Label(
            khung_tham_so,
            text="Khảo sát mặc định: D0 = 20, 40, 60, 80; n = 1, 2, 4; k = 1.0."
        ).grid(row=0, column=8, rowspan=2, padx=15, sticky="w")

        # Khu vực ảnh
        khung_anh = ttk.Frame(self.root, padding=(10, 5))
        khung_anh.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig_anh = Figure(figsize=(10, 4.5), dpi=100)
        self.ax_goc = self.fig_anh.add_subplot(1, 2, 1)
        self.ax_kq = self.fig_anh.add_subplot(1, 2, 2)
        self.fig_anh.tight_layout(pad=3)

        self.canvas_anh = FigureCanvasTkAgg(self.fig_anh, master=khung_anh)
        self.canvas_anh.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Bảng số liệu
        khung_du_lieu = ttk.LabelFrame(self.root, text="Kết quả khảo sát / đánh giá", padding=8)
        khung_du_lieu.pack(side=tk.BOTTOM, fill=tk.BOTH, padx=10, pady=8)

        cot = ("phuong_phap", "d0", "bac", "he_so", "gradient", "sigma")
        self.bang = ttk.Treeview(khung_du_lieu, columns=cot, show="headings", height=7)
        tieu_de = {
            "phuong_phap": "Phương pháp",
            "d0": "D0",
            "bac": "n",
            "he_so": "k / λ",
            "gradient": "Gradient Sobel TB",
            "sigma": "Độ lệch chuẩn σ"
        }
        do_rong = {"phuong_phap": 190, "d0": 80, "bac": 70, "he_so": 90, "gradient": 180, "sigma": 180}
        for c in cot:
            self.bang.heading(c, text=tieu_de[c])
            self.bang.column(c, width=do_rong[c], anchor=tk.CENTER)
        self.bang.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        thanh_cuon = ttk.Scrollbar(khung_du_lieu, orient=tk.VERTICAL, command=self.bang.yview)
        self.bang.configure(yscrollcommand=thanh_cuon.set)
        thanh_cuon.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Label(self.root, textvariable=self.trang_thai_var, relief=tk.SUNKEN, anchor="w").pack(
            side=tk.BOTTOM, fill=tk.X
        )

    @staticmethod
    def _o_nhap(parent, nhan, bien, cot):
        ttk.Label(parent, text=nhan).grid(row=0, column=cot * 2, padx=(8, 3), sticky="e")
        ttk.Entry(parent, textvariable=bien, width=9).grid(row=0, column=cot * 2 + 1, padx=3)

    # ------------------------------------------------------------------
    # DOC ANH VA KIEM TRA THAM SO
    # ------------------------------------------------------------------
    def chon_anh(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh đầu vào",
            filetypes=[("Tệp ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Tất cả", "*.*")]
        )
        if not path:
            return

        anh = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if anh is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh. Vui lòng chọn tệp ảnh hợp lệ.")
            return

        self.anh_goc = anh.astype(np.float32)
        self.duong_dan_anh = path
        self.anh_ket_qua = None
        self.trang_thai_var.set(
            f"Đã tải: {os.path.basename(path)} | Kích thước: {anh.shape[1]} x {anh.shape[0]} | Ảnh xám"
        )
        self.hien_thi_anh(self.anh_goc, None, "Ảnh gốc", "Chưa xử lý")

    def _lay_tham_so(self):
        try:
            d0 = float(self.d0_var.get())
            bac = int(self.bac_var.get())
            k = float(self.k_var.get())
            lam = float(self.lambda_var.get())
            if d0 <= 0 or bac <= 0 or k < 0 or lam < 0:
                raise ValueError
            return d0, bac, k, lam
        except ValueError:
            raise ValueError("D0 và n phải lớn hơn 0; k và λ phải không âm. n phải là số nguyên.")

    def _kiem_tra_anh(self):
        if self.anh_goc is None:
            messagebox.showwarning("Thiếu ảnh", "Bạn hãy chọn ảnh đầu vào trước.")
            return False
        return True

    # ------------------------------------------------------------------
    # BUTTERWORTH HIGH-PASS FILTER
    # ------------------------------------------------------------------
    @staticmethod
    def tao_mat_na_butterworth(chieu_cao, chieu_rong, d0, bac):
        """
        H(u,v) = 1 / (1 + (D0 / D(u,v))^(2n))
        D(u,v): khoảng cách từ điểm tần số đến tâm phổ.
        Tại D=0, đặt H=0 để tránh chia cho 0.
        """
        tam_y, tam_x = chieu_cao // 2, chieu_rong // 2
        y, x = np.ogrid[:chieu_cao, :chieu_rong]
        khoang_cach = np.sqrt((y - tam_y) ** 2 + (x - tam_x) ** 2)

        mat_na = np.zeros((chieu_cao, chieu_rong), dtype=np.float32)
        khac_tam = khoang_cach > 0
        mat_na[khac_tam] = 1.0 / (
            1.0 + (d0 / khoang_cach[khac_tam]) ** (2 * bac)
        )
        return mat_na

    @classmethod
    def loc_butterworth(cls, anh, d0, bac, k):
        """
        1) FFT2: chuyển ảnh sang miền tần số.
        2) FFTSHIFT: đưa tần số thấp về tâm phổ.
        3) Nhân phổ với mặt nạ thông cao Butterworth.
        4) IFFTSHIFT + IFFT2: trở về miền không gian.
        5) Ảnh sắc nét = ảnh gốc + k * thành phần thông cao.
        """
        anh_float = anh.astype(np.float32)
        pho = np.fft.fft2(anh_float)
        pho_dich_tam = np.fft.fftshift(pho)

        mat_na = cls.tao_mat_na_butterworth(anh.shape[0], anh.shape[1], d0, bac)
        pho_sau_loc = pho_dich_tam * mat_na

        pho_ve_goc = np.fft.ifftshift(pho_sau_loc)
        thanh_phan_thong_cao = np.fft.ifft2(pho_ve_goc).real

        anh_sac_net = anh_float + k * thanh_phan_thong_cao
        return np.clip(anh_sac_net, 0, 255), thanh_phan_thong_cao, mat_na

    # ------------------------------------------------------------------
    # LAPLACIAN
    # ------------------------------------------------------------------
    @staticmethod
    def loc_laplacian(anh, lam):
        """
        Mặt nạ 4 lân cận có tâm -4:
            0   1   0
            1  -4   1
            0   1   0
        Công thức tương ứng: g = f - lambda * Laplacian(f).
        """
        mat_na = np.array([[0, 1, 0],
                           [1, -4, 1],
                           [0, 1, 0]], dtype=np.float32)
        lap = cv2.filter2D(anh.astype(np.float32), cv2.CV_32F, mat_na)
        ket_qua = anh.astype(np.float32) - lam * lap
        return np.clip(ket_qua, 0, 255), lap

    # ------------------------------------------------------------------
    # CHI SO DANH GIA
    # ------------------------------------------------------------------
    @staticmethod
    def tinh_gradient_sobel(anh):
        """Gradient trung bình = trung bình sqrt(Gx^2 + Gy^2)."""
        gx = cv2.Sobel(anh.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(anh.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        do_lon_gradient = cv2.magnitude(gx, gy)
        return float(np.mean(do_lon_gradient))

    @staticmethod
    def tinh_sigma_vung_phang(anh):
        """
        Đo sigma tại ROI hình chữ nhật ở giữa ảnh (20% chiều cao và chiều rộng).
        Đây là phép đo tham khảo; người dùng cần kiểm tra ROI thực sự ít chi tiết
        và không chứa đường biên trước khi diễn giải đó là mức nhiễu.
        """
        h, w = anh.shape
        roi_h = max(1, int(h * 0.2))
        roi_w = max(1, int(w * 0.2))
        y1 = max(0, (h - roi_h) // 2)
        x1 = max(0, (w - roi_w) // 2)
        roi = anh[y1:y1 + roi_h, x1:x1 + roi_w]
        return float(np.std(roi))

    @classmethod
    def danh_gia(cls, anh):
        return cls.tinh_gradient_sobel(anh), cls.tinh_sigma_vung_phang(anh)

    # ------------------------------------------------------------------
    # HIEN THI
    # ------------------------------------------------------------------
    def hien_thi_anh(self, anh_goc, anh_kq, ten_goc, ten_kq):
        self.ax_goc.clear()
        self.ax_kq.clear()
        self.ax_goc.imshow(np.clip(anh_goc, 0, 255), cmap="gray", vmin=0, vmax=255)
        self.ax_goc.set_title(ten_goc)
        self.ax_goc.axis("off")

        if anh_kq is not None:
            self.ax_kq.imshow(np.clip(anh_kq, 0, 255), cmap="gray", vmin=0, vmax=255)
        else:
            self.ax_kq.text(0.5, 0.5, "Chưa có kết quả", ha="center", va="center")
        self.ax_kq.set_title(ten_kq)
        self.ax_kq.axis("off")
        self.fig_anh.tight_layout(pad=3)
        self.canvas_anh.draw()

    def them_dong_bang(self, phuong_phap, d0, bac, he_so, gradient, sigma):
        self.bang.insert(
            "", tk.END,
            values=(phuong_phap, d0, bac, he_so, f"{gradient:.4f}", f"{sigma:.4f}")
        )

    # ------------------------------------------------------------------
    # CAC NUT XU LY
    # ------------------------------------------------------------------
    def ap_dung_butterworth(self):
        if not self._kiem_tra_anh():
            return
        try:
            d0, bac, k, _ = self._lay_tham_so()
            kq, _, _ = self.loc_butterworth(self.anh_goc, d0, bac, k)
            self.anh_ket_qua = kq
            gradient, sigma = self.danh_gia(kq)
            self.hien_thi_anh(self.anh_goc, kq, "Ảnh gốc", f"Butterworth: D0={d0:g}, n={bac}, k={k:g}")
            self.them_dong_bang("Butterworth", d0, bac, k, gradient, sigma)
            self.trang_thai_var.set(f"Đã xử lý Butterworth | Gradient={gradient:.4f} | σ={sigma:.4f}")
        except ValueError as e:
            messagebox.showerror("Tham số không hợp lệ", str(e))

    def ap_dung_laplacian(self):
        if not self._kiem_tra_anh():
            return
        try:
            _, _, _, lam = self._lay_tham_so()
            kq, _ = self.loc_laplacian(self.anh_goc, lam)
            self.anh_ket_qua = kq
            gradient, sigma = self.danh_gia(kq)
            self.hien_thi_anh(self.anh_goc, kq, "Ảnh gốc", f"Laplacian: λ={lam:g}")
            self.them_dong_bang("Laplacian", "-", "-", lam, gradient, sigma)
            self.trang_thai_var.set(f"Đã xử lý Laplacian | Gradient={gradient:.4f} | σ={sigma:.4f}")
        except ValueError as e:
            messagebox.showerror("Tham số không hợp lệ", str(e))

    # ------------------------------------------------------------------
    # KHAO SAT TU DONG
    # ------------------------------------------------------------------
    def khao_sat_tu_dong(self):
        if not self._kiem_tra_anh():
            return
        try:
            _, _, k, lam = self._lay_tham_so()
        except ValueError as e:
            messagebox.showerror("Tham số không hợp lệ", str(e))
            return

        # Xóa bảng và dữ liệu khảo sát cũ để tránh trộn các lần chạy.
        for item in self.bang.get_children():
            self.bang.delete(item)
        self.ket_qua_khao_sat = []

        # Khảo sát D0: cố định n=2, k=1.0 theo slide.
        for d0 in [20, 40, 60, 80]:
            bac = 2
            k_su_dung = 1.0
            kq, _, _ = self.loc_butterworth(self.anh_goc, d0, bac, k_su_dung)
            gradient, sigma = self.danh_gia(kq)
            self._luu_ket_qua("Khao sat D0", "Butterworth", d0, bac, k_su_dung, gradient, sigma)

        # Khảo sát n: cố định D0=40, k=1.0 theo slide.
        for bac in [1, 2, 4]:
            d0 = 40
            k_su_dung = 1.0
            kq, _, _ = self.loc_butterworth(self.anh_goc, d0, bac, k_su_dung)
            gradient, sigma = self.danh_gia(kq)
            self._luu_ket_qua("Khao sat n", "Butterworth", d0, bac, k_su_dung, gradient, sigma)

        # Đối chiếu Laplacian trên cùng ảnh đầu vào.
        kq_lap, _ = self.loc_laplacian(self.anh_goc, lam)
        gradient, sigma = self.danh_gia(kq_lap)
        self._luu_ket_qua("Doi chieu", "Laplacian", "-", "-", lam, gradient, sigma)

        self.ve_bieu_do_khao_sat()
        self.trang_thai_var.set(
            f"Hoàn thành khảo sát: {len(self.ket_qua_khao_sat)} cấu hình. "
            "Có thể xuất bảng CSV và lưu biểu đồ."
        )
        messagebox.showinfo(
            "Hoàn thành",
            "Đã khảo sát D0, n và Laplacian.\n"
            "Bảng số liệu đã được cập nhật. Chọn 'Xuất CSV' để lưu kết quả."
        )

    def _luu_ket_qua(self, nhom, phuong_phap, d0, bac, he_so, gradient, sigma):
        dong = {
            "Nhom_khao_sat": nhom,
            "Phuong_phap": phuong_phap,
            "D0": d0,
            "n": bac,
            "He_so_k_lambda": he_so,
            "Gradient_Sobel_trung_binh": gradient,
            "Do_lech_chuan_sigma": sigma
        }
        self.ket_qua_khao_sat.append(dong)
        self.them_dong_bang(phuong_phap, d0, bac, he_so, gradient, sigma)

    # ------------------------------------------------------------------
    # BIEU DO
    # ------------------------------------------------------------------
    def ve_bieu_do_khao_sat(self):
        if not self.ket_qua_khao_sat:
            return

        cua_so = tk.Toplevel(self.root)
        cua_so.title("Biểu đồ khảo sát tham số")
        cua_so.geometry("1000x650")

        fig = Figure(figsize=(10, 6), dpi=100)
        ax1 = fig.add_subplot(2, 1, 1)
        ax2 = fig.add_subplot(2, 1, 2)

        nhom_d0 = [r for r in self.ket_qua_khao_sat if r["Nhom_khao_sat"] == "Khao sat D0"]
        nhom_n = [r for r in self.ket_qua_khao_sat if r["Nhom_khao_sat"] == "Khao sat n"]

        ax1.plot([r["D0"] for r in nhom_d0],
                 [r["Gradient_Sobel_trung_binh"] for r in nhom_d0],
                 marker="o", label="Gradient Sobel")
        ax1.plot([r["D0"] for r in nhom_d0],
                 [r["Do_lech_chuan_sigma"] for r in nhom_d0],
                 marker="s", label="Độ lệch chuẩn σ")
        ax1.set_title("Khảo sát tần số cắt D0 (n=2, k=1.0)")
        ax1.set_xlabel("D0")
        ax1.set_ylabel("Giá trị chỉ số")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot([r["n"] for r in nhom_n],
                 [r["Gradient_Sobel_trung_binh"] for r in nhom_n],
                 marker="o", label="Gradient Sobel")
        ax2.plot([r["n"] for r in nhom_n],
                 [r["Do_lech_chuan_sigma"] for r in nhom_n],
                 marker="s", label="Độ lệch chuẩn σ")
        ax2.set_title("Khảo sát bậc lọc n (D0=40, k=1.0)")
        ax2.set_xlabel("Bậc lọc n")
        ax2.set_ylabel("Giá trị chỉ số")
        ax2.set_xticks([1, 2, 4])
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=cua_so)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Lưu tham chiếu để Matplotlib không bị giải phóng.
        cua_so._figure = fig
        cua_so._canvas = canvas
        self.fig_bieu_do = fig

    def luu_bieu_do(self):
        if not self.ket_qua_khao_sat:
            messagebox.showwarning("Chưa có dữ liệu", "Hãy chạy khảo sát tự động trước.")
            return

        path = filedialog.asksaveasfilename(
            title="Lưu biểu đồ khảo sát",
            defaultextension=".png",
            filetypes=[("Ảnh PNG", "*.png")]
        )
        if not path:
            return

        fig = Figure(figsize=(10, 6), dpi=150)
        ax1 = fig.add_subplot(2, 1, 1)
        ax2 = fig.add_subplot(2, 1, 2)
        nhom_d0 = [r for r in self.ket_qua_khao_sat if r["Nhom_khao_sat"] == "Khao sat D0"]
        nhom_n = [r for r in self.ket_qua_khao_sat if r["Nhom_khao_sat"] == "Khao sat n"]

        ax1.plot([r["D0"] for r in nhom_d0], [r["Gradient_Sobel_trung_binh"] for r in nhom_d0],
                 marker="o", label="Gradient Sobel")
        ax1.plot([r["D0"] for r in nhom_d0], [r["Do_lech_chuan_sigma"] for r in nhom_d0],
                 marker="s", label="Độ lệch chuẩn σ")
        ax1.set_title("Khảo sát D0 (n=2, k=1.0)")
        ax1.set_xlabel("D0")
        ax1.set_ylabel("Giá trị")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot([r["n"] for r in nhom_n], [r["Gradient_Sobel_trung_binh"] for r in nhom_n],
                 marker="o", label="Gradient Sobel")
        ax2.plot([r["n"] for r in nhom_n], [r["Do_lech_chuan_sigma"] for r in nhom_n],
                 marker="s", label="Độ lệch chuẩn σ")
        ax2.set_title("Khảo sát n (D0=40, k=1.0)")
        ax2.set_xlabel("Bậc lọc n")
        ax2.set_ylabel("Giá trị")
        ax2.set_xticks([1, 2, 4])
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        messagebox.showinfo("Đã lưu", f"Đã lưu biểu đồ tại:\n{path}")

    # ------------------------------------------------------------------
    # XUAT CSV
    # ------------------------------------------------------------------
    def xuat_csv(self):
        if not self.ket_qua_khao_sat:
            messagebox.showwarning("Chưa có dữ liệu", "Hãy chạy khảo sát tự động trước.")
            return

        path = filedialog.asksaveasfilename(
            title="Xuất bảng số liệu",
            defaultextension=".csv",
            filetypes=[("Tệp CSV", "*.csv")]
        )
        if not path:
            return

        ten_cot = list(self.ket_qua_khao_sat[0].keys())
        try:
            # utf-8-sig giúp Excel trên Windows nhận tiếng Việt tốt hơn.
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=ten_cot)
                writer.writeheader()
                writer.writerows(self.ket_qua_khao_sat)
            messagebox.showinfo("Đã xuất CSV", f"Đã lưu bảng số liệu tại:\n{path}")
        except OSError as e:
            messagebox.showerror("Lỗi lưu tệp", str(e))


def main():
    root = tk.Tk()
    UngDungLamSacNetAnh(root)
    root.mainloop()


if __name__ == "__main__":
    main()
