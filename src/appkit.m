#import <AppKit/AppKit.h>
#include <math.h>

// No collection here. Seven presentation slots match gui::ITEMS; a missing
// reading breaks the trace rather than drawing a fall to zero.
enum { Channels = 7, History = 60 };
typedef bool (*Refresh)(void *, void *, bool, int, unsigned);

@interface Trace : NSView {
@public
    double points[History];
    NSUInteger length;
    NSColor *color;
    BOOL relative;
}
@end
@implementation Trace
- (void)drawRect:(NSRect)dirty {
    CGFloat w = NSWidth(self.bounds), h = NSHeight(self.bounds);
    [NSColor.quaternaryLabelColor setStroke];
    for (int i=1; i<=3; i++) {
        CGFloat y = round(h*i/4)+0.5;
        [NSBezierPath strokeLineFromPoint:NSMakePoint(0,y) toPoint:NSMakePoint(w,y)];
    }
    double scale = relative ? 1 : 100;
    for (NSUInteger i=0; i<length; i++) scale = fmax(scale,points[i]);
    NSBezierPath *path = [NSBezierPath bezierPath];
    path.lineWidth = 1.8;
    BOOL connected = NO;
    [color set];
    for (NSUInteger i=0; i<length; i++) {
        if (!isfinite(points[i])) { connected = NO; continue; }
        NSPoint p = NSMakePoint(w-3-(length-1-i)*(w-6)/(History-1), 3+points[i]*(h-6)/scale);
        if (connected) [path lineToPoint:p]; else [path moveToPoint:p];
        if (i+1 == length) [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(p.x-2.5,p.y-2.5,5,5)] fill];
        connected = YES;
    }
    [path stroke];
}
@end

static NSTextField *label(NSRect frame, CGFloat size, NSFontWeight weight) {
    NSTextField *v = [NSTextField labelWithString:@""];
    v.frame = frame;
    v.font = [NSFont systemFontOfSize:size weight:weight];
    return v;
}

@interface MonitorUI : NSObject {
@public
    void *state;
    Refresh refresh;
    unsigned mask;
    uint64_t remaining;
    double interval;
    NSStatusItem *items[Channels];
    NSButton *buttons[Channels];
    Trace *traces[Channels];
    NSString *titles[Channels];
    NSArray<NSString *> *names;
    NSPanel *panel;
    NSTextField *clockLabel, *heading, *caption;
    NSTextView *body;
    NSPopover *popover;
    Trace *chart;
    NSInteger selected;
    NSDateFormatter *clock;
    NSString *sampleTime;
}
@end

@implementation MonitorUI
- (void)finish {
    [NSApp stop:nil];
    // Wake run even when stop was requested from an idle timer.
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil subtype:0 data1:0 data2:0] atStart:NO];
}
- (void)toggle:(NSMenuItem *)sender {
    mask ^= 1u << sender.tag;
    [self updateItems];
}
- (void)togglePanel {
    if (panel.visible) [panel orderOut:nil];
    else {
        [panel orderFrontRegardless];
        if (sampleTime) [self sample];
    }
}
- (void)settings:(NSButton *)sender {
    NSMenu *menu = [[NSMenu alloc] initWithTitle:@"RAS"];
    menu.autoenablesItems = NO;
    for (NSInteger i=0; i<Channels; i++) {
        NSMenuItem *option = [menu addItemWithTitle:names[i] action:@selector(toggle:) keyEquivalent:@""];
        option.tag = i;
        option.target = self;
        option.state = (mask & (1u<<i)) ? NSControlStateValueOn : NSControlStateValueOff;
        option.enabled = mask != (1u<<i);
    }
    [menu addItem:NSMenuItem.separatorItem];
    NSMenuItem *desktop = [menu addItemWithTitle:@"Desktop panel" action:@selector(togglePanel) keyEquivalent:@""];
    desktop.target = self;
    desktop.state = panel.visible ? NSControlStateValueOn : NSControlStateValueOff;
    [menu addItemWithTitle:@"Quit RAS" action:@selector(finish) keyEquivalent:@"q"].target = self;
    [menu popUpMenuPositioningItem:nil atLocation:NSMakePoint(0,NSMinY(sender.bounds)) inView:sender];
}
- (void)updateItems {
    for (NSInteger i=0; i<Channels; i++) {
        if (!(mask & (1u<<i))) {
            if (items[i]) [NSStatusBar.systemStatusBar removeStatusItem:items[i]];
            items[i] = nil;
        } else if (!items[i]) {
            items[i] = [NSStatusBar.systemStatusBar statusItemWithLength:NSVariableStatusItemLength];
            NSStatusBarButton *b = items[i].button;
            b.tag = i;
            b.title = titles[i] ?: @"RAS";
            b.font = [NSFont monospacedDigitSystemFontOfSize:12 weight:NSFontWeightMedium];
            b.target = self;
            b.action = @selector(open:);
            b.toolTip = [names[i] stringByAppendingString:@" · Click for detail, right-click for RAS settings"];
            [b sendActionOn:NSEventMaskLeftMouseUp | NSEventMaskRightMouseUp];
        }
    }
}
- (void)updateDetail {
    Trace *source = traces[selected];
    chart->color = source->color;
    chart->relative = source->relative;
    chart->length = source->length;
    memcpy(chart->points, source->points, sizeof(source->points));
    chart.needsDisplay = YES;
    heading.stringValue = [NSString stringWithFormat:@"%@   ·   %@", names[selected], titles[selected]];
    caption.stringValue = [NSString stringWithFormat:@"%@    ·    %lu samples    ·    %.2g s refresh    ·    %@",sampleTime,(unsigned long)source->length,interval,source->relative ? @"auto scale" : @"0–100%"];
}
- (void)open:(NSButton *)sender {
    BOOL closing = popover.shown && selected == sender.tag;
    [popover close];
    if (NSApp.currentEvent.type == NSEventTypeRightMouseUp || (NSApp.currentEvent.modifierFlags & NSEventModifierFlagControl)) {
        [self settings:sender]; return;
    }
    if (closing) return;
    selected = sender.tag;
    refresh(state, (__bridge void *)self, false, (int)selected, mask);
    [self updateDetail];
    [body scrollRangeToVisible:NSMakeRange(0,0)];
    [popover showRelativeToRect:sender.bounds ofView:sender preferredEdge:sender.window == panel ? NSRectEdgeMaxX : NSRectEdgeMinY];
}
- (void)sample {
    @autoreleasepool {
        unsigned visible = panel.visible ? (1u << Channels)-1 : mask;
        if (!refresh(state, (__bridge void *)self, true, popover.shown ? (int)selected : -1, visible)) { [self finish]; return; }
        for (NSInteger i=0; i<Channels; i++) {
            if (!(visible & (1u<<i)) && !(popover.shown && selected==i)) {
                traces[i]->length = 0;
                titles[i] = nil;
            }
        }
        sampleTime = [clock stringFromDate:NSDate.date];
        clockLabel.stringValue = sampleTime;
        if (popover.shown) [self updateDetail];
        if (remaining && --remaining == 0) [self finish];
    }
}
- (void)prepare {
    names = @[@"RAM excluding files", @"CPU activity", @"GPU activity", @"Temperature · CPU °C", @"System power", @"Battery", @"Network · RX + TX"];
    NSArray *colors = @[NSColor.systemTealColor, NSColor.systemGreenColor, NSColor.systemPurpleColor, NSColor.systemOrangeColor, NSColor.systemPinkColor, NSColor.systemBlueColor, NSColor.systemIndigoColor];
    clock = [NSDateFormatter new]; clock.dateFormat = @"HH:mm:ss";
    panel = [[NSPanel alloc] initWithContentRect:NSMakeRect(0,0,346,348) styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskNonactivatingPanel backing:NSBackingStoreBuffered defer:YES];
    panel.title = @"RAS · System";
    panel.releasedWhenClosed = NO;
    panel.hidesOnDeactivate = NO;
    panel.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary;
    NSRect screen = NSScreen.mainScreen.visibleFrame;
    [panel setFrameTopLeftPoint:NSMakePoint(NSMaxX(screen)-370,NSMaxY(screen)-24)];
    for (NSInteger i=0; i<Channels; i++) {
        CGFloat y = 299-43*i;
        buttons[i] = [NSButton buttonWithTitle:@"" target:self action:@selector(open:)];
        buttons[i].frame = NSMakeRect(16,y,135,35);
        buttons[i].bordered = NO;
        buttons[i].alignment = NSTextAlignmentLeft;
        buttons[i].font = [NSFont monospacedDigitSystemFontOfSize:14 weight:NSFontWeightSemibold];
        buttons[i].tag = i;
        buttons[i].toolTip = names[i];
        [panel.contentView addSubview:buttons[i]];
        traces[i] = [[Trace alloc] initWithFrame:NSMakeRect(149,y,180,35)];
        traces[i]->color = colors[i];
        traces[i]->relative = i==3 || i==4 || i==6;
        [panel.contentView addSubview:traces[i]];
    }
    clockLabel = label(NSMakeRect(20,12,130,20),12,NSFontWeightRegular);
    clockLabel.textColor = NSColor.secondaryLabelColor;
    [panel.contentView addSubview:clockLabel];
    NSButton *settings = [NSButton buttonWithTitle:@"Indicators…" target:self action:@selector(settings:)];
    settings.frame = NSMakeRect(213,9,119,27);
    [panel.contentView addSubview:settings];

    popover = [NSPopover new];
    popover.behavior = NSPopoverBehaviorTransient;
    popover.animates = NO;
    NSViewController *vc = [NSViewController new];
    NSView *root = [[NSView alloc] initWithFrame:NSMakeRect(0,0,492,496)];
    vc.view = root;
    heading = label(NSMakeRect(20,452,456,25),18,NSFontWeightSemibold);
    [root addSubview:heading];
    chart = [[Trace alloc] initWithFrame:NSMakeRect(20,370,452,76)];
    [root addSubview:chart];
    caption = label(NSMakeRect(20,343,452,19),12,NSFontWeightRegular);
    caption.textColor = NSColor.secondaryLabelColor;
    [root addSubview:caption];
    NSScrollView *scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(16,15,460,318)];
    scroll.hasVerticalScroller = YES;
    scroll.drawsBackground = NO;
    body = [[NSTextView alloc] initWithFrame:scroll.contentView.bounds];
    body.editable = NO;
    body.drawsBackground = NO;
    body.textColor = NSColor.labelColor;
    body.font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightRegular];
    body.verticallyResizable = YES;
    body.autoresizingMask = NSViewWidthSizable;
    body.textContainer.widthTracksTextView = YES;
    scroll.documentView = body;
    [root addSubview:scroll];
    popover.contentViewController = vc;
    [self updateItems];
}
@end

void ras_value(void *owner, int index, const char *title, double value) {
    MonitorUI *ui = (__bridge MonitorUI *)owner;
    NSString *text = [NSString stringWithUTF8String:title];
    if (![text isEqualToString:ui->titles[index]]) {
        ui->titles[index] = text;
        ui->items[index].button.title = text;
        ui->buttons[index].title = text;
    }
    Trace *trace = ui->traces[index];
    if (trace->length == History) {
        memmove(trace->points,trace->points+1,sizeof(double)*(History-1));
        trace->length--;
    }
    trace->points[trace->length++] = value;
    trace.needsDisplay = YES;
}
void ras_detail(void *owner, const char *text) {
    MonitorUI *ui = (__bridge MonitorUI *)owner;
    ui->body.string = [NSString stringWithUTF8String:text];
}
void ras_run(void *state, Refresh refresh, unsigned mask, bool desktop, double interval, uint64_t count) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        MonitorUI *ui = [MonitorUI new];
        ui->state = state; ui->refresh = refresh; ui->mask = mask;
        ui->interval = interval; ui->remaining = count;
        [ui prepare];
        if (desktop) [ui togglePanel];
        NSTimer *timer = [NSTimer timerWithTimeInterval:interval repeats:YES block:^(NSTimer * __unused t) { [ui sample]; }];
        timer.tolerance = interval * 0.05;
        timer.fireDate = NSDate.date;
        [NSRunLoop.mainRunLoop addTimer:timer forMode:NSRunLoopCommonModes];
        [NSApp run];
        [timer invalidate];
        [ui->popover close];
        [ui->panel orderOut:nil];
        ui->mask = 0;
        [ui updateItems];
    }
}
