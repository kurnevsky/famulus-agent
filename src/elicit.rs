//! What an MCP server asks the user, and the answer it gets back.
//!
//! A server in the middle of a tool call may ask for something only the user
//! can give — a choice, a name, a confirmation — by sending a form: a message,
//! and a flat object schema of strings, numbers, booleans and enums. It is put
//! to the user as the same dialog the `ask` tool draws, one tab per field, and
//! what comes back is checked against the schema before it goes: a number that
//! is not one, or a required field left blank, is said above the form rather
//! than sent for the server to refuse.
//!
//! The form comes one of two ways, depending on the version of the protocol
//! the server speaks: as a request of its own in the middle of the call, or as
//! the call's answer — what the server needs before it will go on — with the
//! call sent again carrying what the user said. Either way the user sees the
//! same form.
//!
//! Served to an editor, the user is in the editor rather than here: when it
//! says it can draw a form, the form goes to it as it came, and its answer
//! comes back the same way.
//!
//! Only forms are taken. A server that wants the user sent to a URL is told
//! no, since a terminal cannot be relied on to open one.

use std::borrow::Cow;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures::future::BoxFuture;

use ratatui::crossterm::event::KeyEvent;
use ratatui::style::Style;
use ratatui::text::Line;
use rmcp::ServiceError;
use rmcp::model::{
  ClientCapabilities, ClientConfig, ConstTitle, DEFAULT_MRTR_MAX_ROUNDS, ElicitRequestParams, ElicitResult,
  ElicitationAction, ElicitationCapability, ElicitationSchema, EnumSchema, ErrorData, FormElicitationCapability,
  Implementation, InputRequest, InputRequests, InputRequiredResult, InputResponses, MultiSelectEnumSchema,
  PrimitiveSchemaDefinition, ProgressNotificationParam, PromptArgument, SingleSelectEnumSchema, StringSchema,
};
use rmcp::service::{NotificationContext, RequestContext, RoleClient};
use serde_json::{Map, Value};

use crate::ask::{Answer, Choice, Dialog, Question, Refusal};
use crate::markdown::wrap_text;
use crate::modal::Component;
use crate::theme::theme;

/// Somewhere else to put a form: given who is asking, what they say and the
/// schema to fill in, it comes back with the answer the server gets.
pub type Forward = Arc<dyn Fn(String, String, ElicitationSchema) -> BoxFuture<'static, ElicitResult> + Send + Sync>;

/// The client side of one server's connection: what it says it can do, and
/// what it does when asked.
impl rmcp::ClientHandler for crate::mcp::Watch {
  async fn create_elicitation(
    &self,
    request: ElicitRequestParams,
    _context: RequestContext<RoleClient>,
  ) -> Result<ElicitResult, ErrorData> {
    Ok(self.asker().answer(request).await)
  }

  async fn on_tool_list_changed(&self, context: NotificationContext<RoleClient>) {
    self.changed(&context.peer).await;
  }

  async fn on_resource_list_changed(&self, context: NotificationContext<RoleClient>) {
    self.resources_changed(&context.peer).await;
  }

  async fn on_prompt_list_changed(&self, context: NotificationContext<RoleClient>) {
    self.prompts_changed(&context.peer).await;
  }

  async fn on_progress(&self, note: ProgressNotificationParam, _context: NotificationContext<RoleClient>) {
    self.progress.heard(note);
  }

  /// Forms and nothing else, under this program's own name rather than the
  /// library's.
  fn get_info(&self) -> ClientConfig {
    let capabilities = ClientCapabilities::builder()
      .enable_elicitation_with(ElicitationCapability::new().with_form(FormElicitationCapability::new()))
      .build();
    ClientConfig::new(
      capabilities,
      Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
    )
  }
}

// ---------------------------------------------------------------- asking

/// Who puts what one server asks to the user: in the server's name, through
/// the `host` the user is behind.
#[derive(Clone)]
pub struct Asker {
  server: String,
  host: crate::modal::Host,
}

impl crate::mcp::Watch {
  /// Whoever answers what this server asks.
  pub fn asker(&self) -> Asker {
    Asker::new(&self.server, self.host.clone())
  }
}

impl Asker {
  /// What `server` asks, put to the user through `host`.
  pub fn new(server: &str, host: crate::modal::Host) -> Self {
    Self {
      server: server.to_string(),
      host,
    }
  }

  /// What the user says to `request`. Only a form is put to them; anything
  /// else is declined, which leaves the server to go on without.
  pub async fn answer(&self, request: ElicitRequestParams) -> ElicitResult {
    let ElicitRequestParams::FormElicitationParams {
      message,
      requested_schema,
      ..
    } = request
    else {
      return ElicitResult::new(ElicitationAction::Decline);
    };
    if let Some(forward) = self.host.forward() {
      return forward(self.server.clone(), message, requested_schema).await;
    }
    let form = Form::new(&self.server, message, &requested_schema);
    // Put away unanswered — the run was stopped — is the user walking away,
    // which the protocol has its own word for.
    self
      .host
      .show(form)
      .await
      .unwrap_or_else(|| ElicitResult::new(ElicitationAction::Cancel))
  }

  /// Answers to everything a server asked before it would go on, each under
  /// the key it was asked under, asked one after another so the user is
  /// never shown two forms at once.
  async fn fulfil(&self, requests: InputRequests) -> Result<InputResponses, ServiceError> {
    let mut answers = InputResponses::new();
    for (key, request) in requests {
      // The model, or folders to work in: neither was offered when the
      // server came up, and one that asks anyway has nothing to go on with.
      let InputRequest::Elicitation(request) = request else {
        return Err(ServiceError::McpError(ErrorData::invalid_request(
          format!(
            "{} asked for something other than a form, which is all this client answers",
            self.server
          ),
          None,
        )));
      };
      let answer = serde_json::to_value(self.answer(request.params).await)
        .map_err(|err| ServiceError::McpError(ErrorData::internal_error(err.to_string(), None)))?;
      answers.insert(key, answer);
    }
    Ok(answers)
  }
}

/// What one try at a request came back with: what it was for, or what the
/// server wants first.
#[derive(Debug)]
pub enum Round<T> {
  Done(T),
  Asks(InputRequiredResult),
}

/// Send a request, and send it again with the answers to whatever the server
/// asks before it will say what came of it, until it does. `send` is given
/// what to send with it each time: the answers, and the state the server
/// asked to have back as it was — both `None` the first time.
///
/// A server can also ask only to be tried again, to shed load; it is, a
/// little later each time. Either way it gets so many tries and no more, so
/// one that never answers does not hold the call forever.
pub async fn rounds<T, F, Fut>(asker: &Asker, mut send: F) -> Result<T, ServiceError>
where
  F: FnMut(Option<InputResponses>, Option<String>) -> Fut,
  Fut: Future<Output = Result<Round<T>, ServiceError>>,
{
  let (mut answers, mut state) = (None, None);
  let mut waits = 0;
  for round in 1..=DEFAULT_MRTR_MAX_ROUNDS {
    let asked = match send(answers.take(), state.take()).await? {
      Round::Done(done) => return Ok(done),
      Round::Asks(asked) => asked,
    };
    let requests = asked.input_requests.unwrap_or_default();
    if requests.is_empty() && asked.request_state.is_none() {
      return Err(ServiceError::UnexpectedResponse);
    }
    if round == DEFAULT_MRTR_MAX_ROUNDS {
      break;
    }
    if requests.is_empty() {
      tokio::time::sleep(Duration::from_millis((50 << waits).min(250))).await;
      waits = (waits + 1).min(3);
    } else {
      waits = 0;
      answers = Some(asker.fulfil(requests).await?);
    }
    state = asked.request_state;
  }
  Err(ServiceError::InputRequiredRoundsExceeded {
    max_rounds: DEFAULT_MRTR_MAX_ROUNDS,
  })
}

// ---------------------------------------------------------------- the form

/// The values a field may take, each with the label it is offered under.
type Options = Vec<(String, String)>;

/// What one field takes.
#[derive(Clone, Debug, PartialEq)]
enum Kind {
  Text {
    min: Option<u32>,
    max: Option<u32>,
  },
  Number {
    min: Option<f64>,
    max: Option<f64>,
  },
  Integer {
    min: Option<i64>,
    max: Option<i64>,
  },
  Boolean,
  /// One of these values.
  One(Options),
  /// Any of these, with bounds on how many.
  Many {
    options: Options,
    min: Option<u64>,
    max: Option<u64>,
  },
}

impl Kind {
  /// What the dialog offers to choose from, in order.
  fn labels(&self) -> Vec<String> {
    match self {
      Kind::Boolean => vec![YES.to_string(), NO.to_string()],
      Kind::One(options) | Kind::Many { options, .. } => options.iter().map(|(label, _)| label.clone()).collect(),
      _ => Vec::new(),
    }
  }
}

/// One property of the schema, as the dialog asks it.
#[derive(Clone, Debug)]
struct Field {
  key: String,
  /// What the user knows it by.
  name: String,
  kind: Kind,
  required: bool,
}

/// What a field of a kind this client does not know takes.
const ANYTHING: Kind = Kind::Text { min: None, max: None };

const YES: &str = "Yes";
const NO: &str = "No";

/// A form from a server, being filled in.
pub struct Form {
  /// What the frame around it says it is.
  title: String,
  message: String,
  fields: Vec<Field>,
  dialog: Dialog,
  /// Why the last attempt to submit was not sent, until the next key.
  error: Option<String>,
}

impl Form {
  pub fn new(server: &str, message: String, schema: &ElicitationSchema) -> Self {
    let required = schema.required.as_deref().unwrap_or_default();
    let (fields, questions): (Vec<Field>, Vec<Question>) = schema
      .properties
      .iter()
      .map(|(key, property)| field(key, property, required.contains(key)))
      .unzip();
    Self {
      title: format!("{server} is asking"),
      message,
      fields,
      dialog: Dialog::new(questions),
      error: None,
    }
  }

  /// The arguments a server's prompt takes, sent as `/command`: a line of
  /// text each, in the order the server gives them — which a schema's
  /// properties do not keep — with the ones already `given` filled in, and
  /// the first required one still missing asked first.
  pub fn arguments(command: &str, message: String, arguments: &[PromptArgument], given: &Map<String, Value>) -> Self {
    let (fields, questions): (Vec<Field>, Vec<Question>) = arguments
      .iter()
      .map(|argument| {
        let mut text = StringSchema::new();
        if let Some(title) = &argument.title {
          text = text.title(title.clone());
        }
        if let Some(description) = &argument.description {
          text = text.description(description.clone());
        }
        let required = argument.required == Some(true);
        field(&argument.name, &PrimitiveSchemaDefinition::String(text), required)
      })
      .unzip();
    let mut dialog = Dialog::new(questions);
    for (index, field) in fields.iter().enumerate() {
      if let Some(Value::String(text)) = given.get(&field.key)
        && !text.is_empty()
      {
        dialog.fill(index, text);
      }
    }
    let missing = fields
      .iter()
      .position(|field| field.required && !given.contains_key(&field.key));
    dialog.open(missing.unwrap_or(0));
    Self {
      title: command.to_string(),
      message,
      fields,
      dialog,
      error: None,
    }
  }

  /// What the answers come to as the object the schema describes, or what is
  /// wrong with them, for the user to put right.
  fn content(&self, answers: &[(usize, Answer)]) -> Result<Map<String, Value>, String> {
    let mut content = Map::new();
    for (index, answer) in answers {
      let Some(field) = self.fields.get(*index) else {
        continue;
      };
      if let Some(value) = value(field, answer)? {
        content.insert(field.key.clone(), value);
      }
    }
    let missing: Vec<&str> = self
      .fields
      .iter()
      .filter(|field| field.required && !content.contains_key(&field.key))
      .map(|field| field.name.as_str())
      .collect();
    match missing.is_empty() {
      true => Ok(content),
      false => Err(format!("Required: {}", missing.join(", "))),
    }
  }
}

impl Component for Form {
  type Output = ElicitResult;

  fn title(&self) -> String {
    self.title.clone()
  }

  fn key(&mut self, key: KeyEvent) -> Option<ElicitResult> {
    self.error = None;
    let outcome = self.dialog.key(key)?;
    match outcome.refused {
      Some(Refusal::Cancelled) => return Some(ElicitResult::new(ElicitationAction::Cancel)),
      Some(Refusal::Declined) => return Some(ElicitResult::new(ElicitationAction::Decline)),
      None => {}
    }
    match self.content(&outcome.answers) {
      Ok(content) => Some(ElicitResult::new(ElicitationAction::Accept).with_content(Value::Object(content))),
      // The dialog is still where it was, answers and all, so what is wrong
      // can be put right in place.
      Err(error) => {
        self.error = Some(error);
        None
      }
    }
  }

  fn paste(&mut self, text: &str) {
    self.dialog.paste(text);
  }

  fn lines(&self, width: u16) -> (Vec<Line<'static>>, usize) {
    let mut lines = wrap_text(&self.message, width, Style::default());
    lines.push(Line::raw(""));
    if let Some(error) = &self.error {
      lines.extend(wrap_text(
        &format!("⚠ {error}"),
        width,
        Style::default().fg(theme().ui.warning),
      ));
      lines.push(Line::raw(""));
    }
    let (form, focus) = self.dialog.lines(width);
    let focus = focus + lines.len();
    lines.extend(form);
    (lines, focus)
  }
}

type Text = Option<Cow<'static, str>>;

/// One property as a field, and as the question the dialog asks for it.
fn field(key: &str, property: &PrimitiveSchemaDefinition, required: bool) -> (Field, Question) {
  let (title, description, kind): (&Text, &Text, Kind) = match property {
    PrimitiveSchemaDefinition::String(s) => (
      &s.title,
      &s.description,
      Kind::Text {
        min: s.min_length,
        max: s.max_length,
      },
    ),
    PrimitiveSchemaDefinition::Number(n) => (
      &n.title,
      &n.description,
      Kind::Number {
        min: n.minimum,
        max: n.maximum,
      },
    ),
    PrimitiveSchemaDefinition::Integer(n) => (
      &n.title,
      &n.description,
      Kind::Integer {
        min: n.minimum,
        max: n.maximum,
      },
    ),
    PrimitiveSchemaDefinition::Boolean(b) => (&b.title, &b.description, Kind::Boolean),
    PrimitiveSchemaDefinition::Enum(e) => choices(e).unwrap_or((&None, &None, ANYTHING)),
    // A kind of property newer than this client is still something to type:
    // the server says what is wrong with it, if anything is.
    _ => (&None, &None, ANYTHING),
  };
  let name = title.as_deref().unwrap_or(key).to_string();
  let mut question = description.as_deref().unwrap_or(&name).to_string();
  if required {
    question.push_str(" (required)");
  }
  let asked = Question {
    question,
    header: name.clone(),
    options: kind
      .labels()
      .into_iter()
      .map(|label| Choice {
        label,
        description: String::new(),
      })
      .collect(),
    multi_select: matches!(kind, Kind::Many { .. }),
    options_only: matches!(kind, Kind::Boolean | Kind::One(_) | Kind::Many { .. }),
  };
  let field = Field {
    key: key.to_string(),
    name,
    kind,
    required,
  };
  (field, asked)
}

/// An enum's title and description, and what it takes — offered under the
/// titles of its values, where it gives them. `None` is a kind of enum newer
/// than this client.
fn choices(schema: &EnumSchema) -> Option<(&Text, &Text, Kind)> {
  let same = |values: &[String]| values.iter().map(|v| (v.clone(), v.clone())).collect();
  let titled = |values: &[ConstTitle]| values.iter().map(|c| (c.title.clone(), c.const_.clone())).collect();
  Some(match schema {
    EnumSchema::Single(SingleSelectEnumSchema::Untitled(s)) => (&s.title, &s.description, Kind::One(same(&s.enum_))),
    EnumSchema::Single(SingleSelectEnumSchema::Titled(s)) => (&s.title, &s.description, Kind::One(titled(&s.one_of))),
    EnumSchema::Legacy(s) => {
      let labels = s.enum_names.as_ref().unwrap_or(&s.enum_);
      let options = labels.iter().cloned().zip(s.enum_.iter().cloned()).collect();
      (&s.title, &s.description, Kind::One(options))
    }
    EnumSchema::Multi(MultiSelectEnumSchema::Untitled(s)) => (
      &s.title,
      &s.description,
      Kind::Many {
        options: same(&s.items.enum_),
        min: s.min_items,
        max: s.max_items,
      },
    ),
    EnumSchema::Multi(MultiSelectEnumSchema::Titled(s)) => (
      &s.title,
      &s.description,
      Kind::Many {
        options: titled(&s.items.any_of),
        min: s.min_items,
        max: s.max_items,
      },
    ),
    _ => return None,
  })
}

/// What one answer is as the value the field takes. `None` is no answer —
/// an empty text row — which leaves the field out rather than sending it
/// blank.
fn value(field: &Field, answer: &Answer) -> Result<Option<Value>, String> {
  let name = &field.name;
  match (&field.kind, answer) {
    (_, Answer::Typed(text)) if text.trim().is_empty() => Ok(None),
    (Kind::Text { min, max }, Answer::Typed(text)) => {
      within(text.chars().count() as u32, *min, *max)
        .map_err(|range| format!("{name} must be {range} characters long"))?;
      Ok(Some(Value::String(text.clone())))
    }
    (Kind::Number { min, max }, Answer::Typed(text)) => {
      let number: f64 = text.trim().parse().map_err(|_| format!("{name} must be a number"))?;
      within(number, *min, *max).map_err(|range| format!("{name} must be {range}"))?;
      Ok(serde_json::Number::from_f64(number).map(Value::Number))
    }
    (Kind::Integer { min, max }, Answer::Typed(text)) => {
      let number: i64 = text
        .trim()
        .parse()
        .map_err(|_| format!("{name} must be a whole number"))?;
      within(number, *min, *max).map_err(|range| format!("{name} must be {range}"))?;
      Ok(Some(Value::from(number)))
    }
    (Kind::Boolean, Answer::Chose(label)) => Ok(Some(Value::Bool(label == YES))),
    (Kind::One(options), Answer::Chose(label)) => Ok(pick(options, label).map(Value::String)),
    (Kind::Many { options, min, max }, Answer::Ticked(labels)) => {
      within(labels.len() as u64, *min, *max).map_err(|range| format!("{name} takes {range} choices"))?;
      let picked = labels.iter().filter_map(|label| pick(options, label));
      Ok(Some(Value::Array(picked.map(Value::String).collect())))
    }
    // An answer of a shape the question was not asked in: nothing the dialog
    // gives, since the rows it offers are the ones the kind allows.
    _ => Ok(None),
  }
}

/// The value behind the label the user picked.
fn pick(options: &Options, label: &str) -> Option<String> {
  options
    .iter()
    .find(|(shown, _)| shown == label)
    .map(|(_, value)| value.clone())
}

/// Whether `value` keeps to the bounds, and when it does not, the bounds in
/// words for a sentence saying so.
fn within<T: PartialOrd + std::fmt::Display>(value: T, min: Option<T>, max: Option<T>) -> Result<(), String> {
  let low = min.as_ref().is_some_and(|min| value < *min);
  let high = max.as_ref().is_some_and(|max| value > *max);
  if !low && !high {
    return Ok(());
  }
  Err(match (min, max) {
    (Some(min), Some(max)) => format!("between {min} and {max}"),
    (Some(min), None) => format!("at least {min}"),
    (None, Some(max)) => format!("at most {max}"),
    (None, None) => unreachable!("out of no bounds"),
  })
}

#[cfg(test)]
mod tests {
  use ratatui::crossterm::event::{KeyCode, KeyModifiers};

  use super::*;

  fn form(schema: serde_json::Value) -> Form {
    let schema: ElicitationSchema = serde_json::from_value(schema).expect("a schema");
    Form::new("srv", "Tell me.".into(), &schema)
  }

  fn press(form: &mut Form, code: KeyCode) -> Option<ElicitResult> {
    form.key(KeyEvent::new(code, KeyModifiers::NONE))
  }

  fn type_in(form: &mut Form, text: &str) {
    for c in text.chars() {
      assert!(press(form, KeyCode::Char(c)).is_none());
    }
  }

  fn text(form: &Form) -> String {
    let (lines, _) = form.lines(60);
    lines.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n")
  }

  #[test]
  fn each_kind_of_field_is_asked_the_way_it_is_answered() {
    let form = form(serde_json::json!({
      "type": "object",
      "properties": {
        "a_name": { "type": "string", "title": "Name" },
        "b_size": { "type": "string", "oneOf": [
          { "const": "s", "title": "Small" },
          { "const": "l", "title": "Large" },
        ] },
        "c_tags": { "type": "array", "items": { "type": "string", "enum": ["x", "y"] } },
        "d_ok": { "type": "boolean" },
      },
      "required": ["a_name"],
    }));
    let kinds: Vec<&Kind> = form.fields.iter().map(|field| &field.kind).collect();
    assert!(matches!(kinds[0], Kind::Text { .. }));
    assert_eq!(
      kinds[1],
      &Kind::One(vec![("Small".into(), "s".into()), ("Large".into(), "l".into())])
    );
    assert!(matches!(kinds[2], Kind::Many { .. }));
    assert_eq!(kinds[3], &Kind::Boolean);
    let shown = text(&form);
    assert!(shown.starts_with("Tell me."), "the server's message first: {shown}");
    assert!(shown.contains("Name (required)"), "{shown}");
    assert_eq!(form.title(), "srv is asking");
  }

  #[test]
  fn answers_go_back_as_the_values_the_schema_names() {
    let mut form = form(serde_json::json!({
      "type": "object",
      "properties": {
        "count": { "type": "integer", "maximum": 5 },
        "size": { "type": "string", "oneOf": [
          { "const": "s", "title": "Small" },
          { "const": "l", "title": "Large" },
        ] },
      },
    }));
    // A number over the bound is said, and the form stays up.
    type_in(&mut form, "9");
    assert!(press(&mut form, KeyCode::Enter).is_none());
    press(&mut form, KeyCode::Down);
    assert!(press(&mut form, KeyCode::Enter).is_none(), "Large, then the review");
    assert!(press(&mut form, KeyCode::Enter).is_none(), "refused");
    assert!(text(&form).contains("count must be at most 5"), "{}", text(&form));

    press(&mut form, KeyCode::Tab);
    press(&mut form, KeyCode::Backspace);
    type_in(&mut form, "4");
    press(&mut form, KeyCode::Enter);
    press(&mut form, KeyCode::Tab);
    let result = press(&mut form, KeyCode::Enter).expect("submitted");
    assert_eq!(result.action, ElicitationAction::Accept);
    assert_eq!(result.content, Some(serde_json::json!({ "count": 4, "size": "l" })));
  }

  #[test]
  fn walking_away_and_saying_no_are_told_apart() {
    let schema = serde_json::json!({
      "type": "object",
      "properties": { "a": { "type": "boolean" }, "b": { "type": "boolean" } },
    });
    let mut walked = form(schema.clone());
    let result = press(&mut walked, KeyCode::Esc).expect("gone");
    assert_eq!(result.action, ElicitationAction::Cancel);

    let mut refused = form(schema);
    press(&mut refused, KeyCode::BackTab);
    press(&mut refused, KeyCode::Down);
    let result = press(&mut refused, KeyCode::Enter).expect("Cancel on the submit tab");
    assert_eq!(result.action, ElicitationAction::Decline);
    assert_eq!(result.content, None);
  }

  #[test]
  fn a_prompts_arguments_are_asked_in_order_with_what_was_given_filled_in() {
    let arguments = [
      PromptArgument::new("zone").with_required(false),
      PromptArgument::new("pr").with_title("Pull request").with_required(true),
    ];
    let mut given = Map::new();
    given.insert("zone".into(), Value::String("src".into()));
    let mut form = Form::arguments("/notes:review", "Review a change.".into(), &arguments, &given);
    assert_eq!(form.title(), "/notes:review");
    // In the server's order, not the alphabet's.
    let keys: Vec<&str> = form.fields.iter().map(|field| field.key.as_str()).collect();
    assert_eq!(keys, ["zone", "pr"]);
    // Opened at the one still missing: what is typed answers it.
    type_in(&mut form, "12");
    assert!(press(&mut form, KeyCode::Enter).is_none(), "on to the review");
    let result = press(&mut form, KeyCode::Enter).expect("submitted");
    assert_eq!(result.action, ElicitationAction::Accept);
    assert_eq!(result.content, Some(serde_json::json!({ "zone": "src", "pr": "12" })));
  }

  #[test]
  fn a_required_field_left_blank_is_named() {
    let mut form = form(serde_json::json!({
      "type": "object",
      "properties": { "who": { "type": "string", "title": "Who" } },
      "required": ["who"],
    }));
    assert!(press(&mut form, KeyCode::Enter).is_none());
    assert!(text(&form).contains("Required: Who"), "{}", text(&form));
    type_in(&mut form, "me");
    let result = press(&mut form, KeyCode::Enter).expect("answered");
    assert_eq!(result.content, Some(serde_json::json!({ "who": "me" })));
  }

  // ------------------------------------------------------------ rounds

  /// Someone to ask with no one at the other end: a form put to them is put
  /// away unanswered, which the server is told is the user walking away.
  fn nobody() -> Asker {
    let (tx, _) = tokio::sync::mpsc::unbounded_channel();
    Asker {
      server: "srv".into(),
      host: crate::modal::Host::new(tx),
    }
  }

  /// The server wanting the answers to `requests`, and `state` back.
  fn asks(requests: serde_json::Value, state: Option<&str>) -> Round<&'static str> {
    let requests: InputRequests = serde_json::from_value(requests).expect("requests");
    Round::Asks(InputRequiredResult::new(Some(requests), state.map(str::to_string)))
  }

  fn seats() -> serde_json::Value {
    serde_json::json!({ "seats": { "method": "elicitation/create", "params": {
      "mode": "form",
      "message": "How many?",
      "requestedSchema": { "type": "object", "properties": { "n": { "type": "integer" } } },
    }}})
  }

  #[tokio::test]
  async fn what_a_server_asks_between_tries_is_answered_and_its_state_handed_back() {
    let mut sent = Vec::new();
    let done = rounds(&nobody(), |answers, state| {
      sent.push((answers.clone(), state.clone()));
      let round = match sent.len() {
        1 => asks(seats(), Some("one")),
        _ => Round::Done("booked"),
      };
      async move { Ok(round) }
    })
    .await
    .expect("answered");
    assert_eq!(done, "booked");
    assert_eq!(sent[0], (None, None), "nothing to send with it at first");
    let (answers, state) = &sent[1];
    assert_eq!(answers.as_ref().expect("answers")["seats"]["action"], "cancel");
    assert_eq!(state.as_deref(), Some("one"), "as it was");
  }

  #[tokio::test]
  async fn a_server_that_never_stops_asking_is_given_up_on() {
    let mut tries = 0;
    let err = rounds(&nobody(), |_, _| {
      tries += 1;
      async { Ok(asks(seats(), None)) }
    })
    .await
    .expect_err("never answered");
    assert!(matches!(err, ServiceError::InputRequiredRoundsExceeded { .. }), "{err}");
    assert_eq!(tries, DEFAULT_MRTR_MAX_ROUNDS);
  }

  #[tokio::test]
  async fn a_server_asking_for_nothing_or_for_the_model_is_not_tried_again() {
    let mut tries = 0;
    let err = rounds(&nobody(), |_, _| {
      tries += 1;
      async { Ok(Round::<()>::Asks(InputRequiredResult::new(None, None))) }
    })
    .await
    .expect_err("asked for nothing");
    assert!(matches!(err, ServiceError::UnexpectedResponse), "{err}");
    assert_eq!(tries, 1);

    let sampling = serde_json::json!({ "think": { "method": "sampling/createMessage", "params": {
      "messages": [], "maxTokens": 1,
    }}});
    let err = rounds(&nobody(), |_, _| {
      let round = asks(sampling.clone(), None);
      async move { Ok(round) }
    })
    .await
    .expect_err("not lent the model");
    assert!(err.to_string().contains("other than a form"), "{err}");
  }
}
