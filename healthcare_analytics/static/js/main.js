document.addEventListener("DOMContentLoaded", function () {
    // Theme initialization
    const savedTheme = localStorage.getItem("healthpredict_theme") || "light";
    document.documentElement.setAttribute("data-theme", savedTheme);

    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
        themeBtn.addEventListener("click", function () {
            const current = document.documentElement.getAttribute("data-theme") || "light";
            const next = current === "dark" ? "light" : "dark";
            document.documentElement.setAttribute("data-theme", next);
            localStorage.setItem("healthpredict_theme", next);
        });
    }

    // Sidebar collapse (desktop) & toggle (mobile)
    const sidebar = document.getElementById("sidebar");
    const menuToggle = document.getElementById("menu-toggle");
    if (menuToggle && sidebar) {
        menuToggle.addEventListener("click", function () {
            if (window.innerWidth <= 768) {
                sidebar.classList.toggle("open");
            } else {
                sidebar.classList.toggle("collapsed");
            }
        });
    }

    // Profile dropdown
    const profileBtn = document.getElementById("profile-btn");
    const profileMenu = document.getElementById("profile-menu");
    if (profileBtn && profileMenu) {
        profileBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            profileMenu.classList.toggle("open");
        });
        document.addEventListener("click", function () {
            profileMenu.classList.remove("open");
        });
    }

    // Dynamic local-time greeting on dashboard
    const greetingEl = document.getElementById("dynamic-greeting");
    if (greetingEl) {
        const hour = new Date().getHours();
        let greeting = "Good Evening";
        if (hour < 12) greeting = "Good Morning";
        else if (hour < 17) greeting = "Good Afternoon";
        greetingEl.textContent = `${greeting}, Administrator`;
    }

    // Initialize Lucide icons if loaded
    if (window.lucide) {
        window.lucide.createIcons();
    }
});
