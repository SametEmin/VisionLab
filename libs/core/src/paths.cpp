#include "visionlab/core/paths.hpp"

#include <cstdlib>
#include <filesystem>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace fs = std::filesystem;

std::filesystem::path visionlab_resource_root() {
#ifdef __APPLE__
    char buf[4096];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) {
        fs::path exe = fs::weakly_canonical(buf);
        // MacOS/VisionLab -> Contents -> Resources
        auto contents = exe.parent_path().parent_path();
        auto resources = contents / "Resources";
        if (fs::is_directory(resources / "models")) {
            return resources;
        }
        // Dev: run from build/ next to project
        auto project = exe.parent_path().parent_path();
        if (fs::is_directory(project / "models")) {
            return project;
        }
        if (fs::is_directory(exe.parent_path().parent_path().parent_path() / "models")) {
            return exe.parent_path().parent_path().parent_path();
        }
    }
#endif
    if (fs::is_directory("models")) {
        return fs::current_path();
    }
    return fs::current_path();
}

std::string visionlab_model(const std::string& relative) {
    auto p = visionlab_resource_root() / relative;
    return p.string();
}

std::string visionlab_ensure_dir(const std::string& name) {
    auto p = visionlab_resource_root() / name;
    std::error_code ec;
    fs::create_directories(p, ec);
    // Also allow writing beside executable for .app (use Application Support-like under Resources)
    return p.string();
}
