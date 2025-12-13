let currentPage = 1;
let lastPage = 1;

setInterval(() => {
    loadAttendance(currentPage);
}, 8000); // refresh every 8 seconds


// ---------------- Loader ----------------
function showLoader() {
    document.getElementById("loader").style.display = "block";
}
function hideLoader() {
    document.getElementById("loader").style.display = "none";
}

// ---------------- Load Attendance ----------------
async function loadAttendance(page = 1) {
    showLoader();

    currentPage = page;

    const name = document.getElementById("searchName").value.trim();
    const date = document.getElementById("searchDate").value;

    let url = `/api/attendance?page=${page}`;

    if (name) url += `&name=${encodeURIComponent(name)}`;
    if (date) url += `&date=${encodeURIComponent(date)}`;

    try {
        const res = await fetch(url);
        const data = await res.json();

        const tbody = document.querySelector("#attendanceTable tbody");
        tbody.innerHTML = "";

        if (!data.rows || data.rows.length === 0) {
            tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; padding:10px;">No records</td></tr>`;
        } else {
            data.rows.forEach(row => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td>${row.id}</td>
                    <td>${row.name}</td>
                    <td>${row.date}</td>
                    <td>${row.time}</td>
                    <td>${row.status}</td>
                    <td>
                        ${row.image_path 
                            ? `<img src="/images/${row.image_path.split("\\").pop()}" style="width:60px; border-radius:6px;">`
                            : "—"
                        }
                    </td>
                `;
                tbody.appendChild(tr);
            });
        }

        lastPage = Math.ceil(data.total / data.per_page);
        document.getElementById("pageInfo").textContent =
            `Page ${currentPage} of ${lastPage}`;

    } catch (err) {
        alert("Failed to load attendance: " + err);
    }

    hideLoader();
}

// helper: upload image blob/file
async function uploadImageFile(file) {
    const fd = new FormData();
    fd.append("image", file);
    const res = await fetch("/upload_image", { method: "POST", body: fd });
    if (!res.ok) throw new Error("upload failed");
    return (await res.json()).image; // returns filename
}

// helper: mark attendance (after image uploaded)
async function markAttendance({ name, status = "present", image_path = null }) {
    const res = await fetch("/api/mark_attendance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, status, image_path })
    });
    if (!res.ok) {
        const txt = await res.text();
        throw new Error("mark failed: " + txt);
    }
    return res.json();
}

// ---------------- Change Page ----------------
function changePage(direction) {
    const newPage = currentPage + direction;
    if (newPage < 1 || newPage > lastPage) return;
    loadAttendance(newPage);
}

// ---------------- Reset Filters ----------------
function resetFilters() {
    document.getElementById("searchName").value = "";
    document.getElementById("searchDate").value = "";
    loadAttendance(1);
}

// ---------------- Reset Attendance (FULL FIX) ----------------
document.getElementById("resetAttendanceBtn").addEventListener("click", async () => {
    if (!confirm("This will delete ALL attendance records. Continue?")) return;

    showLoader();

    try {
        let res = await fetch("/reset_attendance", { method: "POST" });
        let data = await res.json();

        alert("Attendance reset successfully!");

        // Reload instantly without refresh
        loadAttendance(1);

    } catch (err) {
        alert("Reset failed: " + err);
    }

    hideLoader();
});

// ---------------- Initialize ----------------
loadAttendance(1);
