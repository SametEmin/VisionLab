#import <Cocoa/Cocoa.h>
#include <string>

static void ensure_app() {
    if (NSApp == nil) {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    }
}

// Returns UTF-8 path or empty if cancelled.
std::string macos_open_video_dialog() {
    ensure_app();
    @autoreleasepool {
        NSOpenPanel* panel = [NSOpenPanel openPanel];
        [panel setCanChooseFiles:YES];
        [panel setCanChooseDirectories:NO];
        [panel setAllowsMultipleSelection:NO];
        [panel setAllowedFileTypes:@[ @"mp4", @"mov", @"avi", @"mkv", @"m4v" ]];
        [panel setMessage:@"Choose a video to process"];
        [NSApp activateIgnoringOtherApps:YES];
        if ([panel runModal] == NSModalResponseOK) {
            NSURL* url = [[panel URLs] firstObject];
            if (url) {
                return std::string([[url path] UTF8String]);
            }
        }
    }
    return {};
}

std::string macos_save_panel(const char* default_name) {
    ensure_app();
    @autoreleasepool {
        NSSavePanel* panel = [NSSavePanel savePanel];
        [panel setNameFieldStringValue:default_name ? [NSString stringWithUTF8String:default_name]
                                                    : @"output.mp4"];
        [panel setAllowedFileTypes:@[ @"mp4", @"pdf", @"json", @"csv" ]];
        [NSApp activateIgnoringOtherApps:YES];
        if ([panel runModal] == NSModalResponseOK) {
            NSURL* url = [panel URL];
            if (url) {
                return std::string([[url path] UTF8String]);
            }
        }
    }
    return {};
}

void macos_reveal_in_finder(const char* path) {
    if (!path || !path[0]) {
        return;
    }
    @autoreleasepool {
        NSString* s = [NSString stringWithUTF8String:path];
        [[NSWorkspace sharedWorkspace] selectFile:s
                         inFileViewerRootedAtPath:@""];
    }
}

void macos_open_path(const char* path) {
    if (!path || !path[0]) {
        return;
    }
    @autoreleasepool {
        NSString* s = [NSString stringWithUTF8String:path];
        [[NSWorkspace sharedWorkspace] openFile:s];
    }
}

void macos_alert(const char* title, const char* message) {
    ensure_app();
    @autoreleasepool {
        NSAlert* alert = [[NSAlert alloc] init];
        [alert setMessageText:title ? [NSString stringWithUTF8String:title] : @"VisionLab"];
        [alert setInformativeText:message ? [NSString stringWithUTF8String:message]
                                          : @""];
        [alert addButtonWithTitle:@"OK"];
        [NSApp activateIgnoringOtherApps:YES];
        [alert runModal];
    }
}
