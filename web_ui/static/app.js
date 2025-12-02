let currentPage = 1;
let lastPage = 1;

async function loadAttendance(page = 1) {
    currentPage = page;

    const name = document.getElementById("searchName").value;
    const date = document.getElementById("searchDate").value;

    let url = `/api/attendance?page=${page}`;

    if (name) url += `&name=${name}`;
    if (date) url += `&date=${date}`;

    const res = await fetch(url);
    const data = await res.json();

    const tbody = document.querySelector("#attendanceTable tbody");
    tbody.innerHTML = "";

    data.rows.forEach(row => {
        const tr = document.createElement("tr");

        tr.innerHTML = `
            <td>${row.id}</td>
            <td>${row.name}</td>
            <td>${row.date}</td>
            <td>${row.time}</td>
            <td>${row.status}</td>
            <td>
                ${row.image_path ? `<img src="/images/${row.image_path.split("\\").pop()}">` : "—"}
            </td>
        `;

        tbody.appendChild(tr);
    });

    lastPage = Math.ceil(data.total / data.per_page);
    document.getElementById("pageInfo").innerHTML = `Page ${currentPage} of ${lastPage}`;
}

function changePage(direction) {
    const newPage = currentPage + direction;
    if (newPage < 1 || newPage > lastPage) return;
    loadAttendance(newPage);
}

function resetFilters() {
    document.getElementById("searchName").value = "";
    document.getElementById("searchDate").value = "";
    loadAttendance(1);
}

// load first page on startup
loadAttendance(1);
