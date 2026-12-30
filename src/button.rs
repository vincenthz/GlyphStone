use gpui::{App, ClickEvent, ElementId, SharedString, Window, div, prelude::*, rgb};

type ClickHandler = Box<dyn Fn(&ClickEvent, &mut Window, &mut App) + 'static>;

#[derive(IntoElement)]
pub struct Button {
    id: ElementId,
    label: SharedString,
    disabled: bool,
    active: bool,
    compact: bool,
    on_click: Option<ClickHandler>,
}

impl Button {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            disabled: false,
            active: false,
            compact: false,
            on_click: None,
        }
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn active(mut self, active: bool) -> Self {
        self.active = active;
        self
    }

    pub fn compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Box::new(handler));
        self
    }
}

impl RenderOnce for Button {
    fn render(self, _window: &mut Window, _cx: &mut App) -> impl IntoElement {
        let (bg, border, text_color, hover_bg) = if self.disabled {
            (rgb(0x232328), rgb(0x323238), rgb(0x63636e), rgb(0x232328))
        } else if self.active {
            (rgb(0x2563eb), rgb(0x60a5fa), rgb(0xffffff), rgb(0x3b82f6))
        } else {
            (rgb(0x222227), rgb(0x45454f), rgb(0xf4f4f5), rgb(0x33333c))
        };

        div()
            .id(self.id)
            .flex()
            .flex_none()
            .items_center()
            .justify_center()
            .when(self.compact, |d| d.text_xs().px_2().py_1())
            .when(!self.compact, |d| d.text_sm().px_2p5().py_1())
            .rounded_md()
            .border_1()
            .border_color(border)
            .text_color(text_color)
            .bg(bg)
            .when(!self.disabled, |this| {
                this.cursor_pointer().hover(|style| style.bg(hover_bg))
            })
            .when(!self.disabled, |this| {
                this.when_some(self.on_click, |this, on_click| {
                    this.on_click(move |evt, win, cx| (on_click)(evt, win, cx))
                })
            })
            .child(self.label)
    }
}
