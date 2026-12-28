"""Describes to the linker where Apple's frameworks live on a Mac, and which of their functions we call.
Nothing of Apple's is in here: only the names our own objects ask for (undefined symbols), by library."""
import os, re, sys
OUT = sys.argv[1]; syms = set(open(sys.argv[2]).read().split())
FW = {'Foundation': 'C', 'AppKit': 'C'}
LIB = [ # (library, pattern of the symbols it owns), first match wins
 ('ApplicationServices', r'_CGDisplayCreateUUIDFromDisplayID$'), ('CoreServices', r'_UCKeyTranslate$'), ('CoreGraphics', r'_(CG|kCG)'), ('CoreText', r'_(CT|kCT)'), ('Metal', r'_(MTL)'), ('QuartzCore', r'_(CA|kCA)'), ('CoreVideo', r'_(CV|kCV)'), ('IOSurface', r'_(IOSurface|kIOSurface)'), ('IOKit', r'_(IO|kIO)'),
 ('Security', r'_(Sec|kSec|SSL|Cert)'), ('SystemConfiguration', r'_(SC|kSC)'), ('Carbon', r'_(TIS|kTIS|UCKey|LMGetKbd|KBGet|InstallEventHandler|RemoveEventHandler|GetApplicationEventTarget|RegisterEventHotKey|UnregisterEventHotKey|GetEvent|InstallStandardEventHandler)'),
 ('ApplicationServices', r'_(AX|kAX|TransformProcessType|GetCurrentProcess$|SetFrontProcess|PMSess)'), ('CoreServices', r'_(LS|kLS|FSEvent|UT|kUT|AE|kAE)'), ('WebKit', r'_(WK)'), ('ColorSync', r'_(ColorSync|kColorSync)'), ('CoreFoundation', r'_(CF|kCF|__CF)'),
 ('AppKit', r'_(NSApp|NSAboutPanel|NSWindow|NSView|NSPasteboard|NSFont|NSColor|NSCursor|NSAppearance|NSAccessibility|NSBeep|NSRectFill|NSScreen|NSImage|NSMenu|NSForegroundColor|NSBackgroundColor|NSParagraph|NSEvent|NSWorkspace|NSToolbar|NSText|NSTracking|NSAlert|NSModal|NSStatus|NSCompositing|NSFilenames|NSString(Pboard|From).*Pboard|NSDrag|NSLineBreak)'), ('Foundation', r'_(NS|kNS)'),
 ('libobjc', r'_(objc_|class_|sel_|object_|method_|protocol_|ivar_|imp_|property_|_objc|OBJC_EHTYPE)')]
CL = {'AppKit': r'NS(App|Window|View|Panel|Alert|Menu|Event|Color|Cursor|Font|Image|Screen|Pasteboard|Workspace|Text|Button|Control|Status|Toolbar|Tracking|Responder|Appearance|Bitmap|Visual|Save|Open|Drag|Grid|Stack|Scroll|Bezier|Graphics|Running|Sound|Tab|Title|Sharing|Printing|Print|Document|Split|Layout|Touch|Collection|Box|Slider|Popover|Slider|Gesture|Glass|Background|Dock|Haptic|Magnification|Pan|Click|Rotation|Press|Progress|Search|Secure|Segmented|Stepper|Switch|Table|Token|Outline|Path|Popup|PopUp|Rule|Combo|Clip|Browser|CandidateList|Accessibility)', 'WebKit': r'WK|WebView|DOM', 'QuartzCore': r'CA', 'Metal': r'MTL', 'UniformTypeIdentifiers': r'UT', 'Foundation': r'NS|OS_'}
by = {}; cls = {}
for s in sorted(syms):
    m = re.match(r'_OBJC_(CLASS|METACLASS)_\$_(\w+)$', s)
    if m:
        for f, p in CL.items():
            if re.match(p, m.group(2)): cls.setdefault(f, set()).add(m.group(2)); break
        else: print('class of nobody:', s)
        continue
    if s.startswith('_objc_msgSend$'): continue
    for f, p in LIB:
        if re.match(p, s): by.setdefault(f, set()).add(s); break
T = '[ arm64-macos, x86_64-macos ]'
def tbd(name, path, sy, cl):
    e = f'exports:\n  - targets: {T}\n' + (f"    symbols: [ {', '.join(sorted(sy))} ]\n" if sy else '') + (f"    objc-classes: [ {', '.join(sorted(cl))} ]\n" if cl else '') if sy or cl else ''
    return f"--- !tapi-tbd\ntbd-version: 4\ntargets: {T}\ninstall-name: '{path}'\ncurrent-version: 1\ncompatibility-version: 1\n{e}...\n"
names = {n for n, _ in LIB if n != 'libobjc'} | set(CL) | set(sys.argv[3:])
for n in names:
    d = f'{OUT}/System/Library/Frameworks/{n}.framework'; os.makedirs(d, exist_ok=True); open(f'{d}/{n}.tbd', 'w').write(tbd(n, f'/System/Library/Frameworks/{n}.framework/Versions/{FW.get(n, "A")}/{n}', by.get(n, set()), cls.get(n, set())))
os.makedirs(f'{OUT}/usr/lib', exist_ok=True); open(f'{OUT}/usr/lib/libobjc.tbd', 'w').write(tbd('objc', '/usr/lib/libobjc.A.dylib', by.get('libobjc', set()), set())); open(f'{OUT}/usr/lib/libiconv.tbd', 'w').write(tbd('iconv', '/usr/lib/libiconv.2.dylib', {x for x in syms if 'iconv' in x}, set()))
