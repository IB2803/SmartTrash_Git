document.addEventListener("DOMContentLoaded", function () {
  // 1. KONFIGURASI CHART
  // inisialisasi grafik kosong saat halaman dibuka
  const ctx = document.getElementById("wasteChart").getContext("2d");

  const wasteChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Recyclable", "Hazardous", "Organic", "General"],
      datasets: [
        {
          data: [0, 0, 0, 0], // Data awal nol
          backgroundColor: [
            "#34c759", // Green (Recyclable)
            "#ff3b30", // Red (Hazardous)
            "#ff9500", // Orange (Organic)
            "#007aff", // Blue (General)
          ],
          borderWidth: 0,
          hoverOffset: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "75%", // Membuat lubang tengah donat lebih besar (tipis)
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            color: "#86868b", // Warna teks abu-abu
            font: {
              family: "-apple-system, BlinkMacSystemFont, sans-serif",
              size: 11,
            },
            padding: 20,
            usePointStyle: true, // Titik bulat di legenda, bukan kotak
          },
        },
        tooltip: {
          backgroundColor: "rgba(28, 28, 30, 0.9)",
          titleColor: "#fff",
          bodyColor: "#fff",
          padding: 12,
          cornerRadius: 8,
          displayColors: false,
        },
      },
      animation: {
        animateScale: true,
        animateRotate: true,
      },
    },
  });

  // 2. FUNGSI UPDATE DATA (REAL-TIME)
  // Fungsi buat memanggil API Flask setiap beberapa detik
  function updateStats() {
    fetch("/api/stats")
      .then((response) => response.json())
      .then((data) => {
        // Update Total Scanned
        if (document.getElementById("total_val")) {
          document.getElementById("total_val").innerText = data.total_scanned;
        }

        // UPDATE BARU: Avg Confidence
        if (document.getElementById("confidence_val")) {
          // Tampilkan angka persen (misal: 87%)
          document.getElementById("confidence_val").innerText = data.avg_confidence + "%";

          // Opsional: Ubah warna jika confidence rendah (Merah jika < 50%)
          if (data.avg_confidence < 50) {
            document.getElementById("confidence_val").style.color = "#ff3b30"; // Merah
          } else {
            document.getElementById("confidence_val").style.color = "#34c759"; // Hijau
          }
        }

        // A. Update Angka Total di Dashboard
        const totalElement = document.getElementById("total_val");
        totalElement.innerText = data.total_scanned;

        // B. Update Data Grafik
        // Pastikan urutan array ini sama dengan urutan 'labels' di atas
        wasteChart.data.datasets[0].data = [data.recyclable || 0, data.hazardous || 0, data.organic || 0, data.general || 0];

        // Render ulang grafik dengan transisi halus
        wasteChart.update();
      })
      .catch((error) => console.error("Gagal mengambil data:", error));
  }

  // 3. JALANKAN INTERVAL
  // Panggil fungsi update setiap 1 detik (1000 ms)
  setInterval(updateStats, 1000);

  // Panggil sekali di awal agar tidak menunggu 1 detik
  updateStats();
});
