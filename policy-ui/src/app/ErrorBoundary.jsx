import React from "react";
import { logRenderException } from "../services/api";

function resetKeysChanged(previous = [], next = []) {
  if (previous.length !== next.length) {
    return true;
  }

  return previous.some((value, index) => value !== next[index]);
}

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = {
      hasError: false,
      error: null,
    };
    this.handleRetry = this.handleRetry.bind(this);
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    logRenderException(this.props.name || "Application error boundary", error, errorInfo);
    console.error("[UI] ErrorBoundary captured render failure", {
      boundary: this.props.name || "Application error boundary",
      path:
        typeof window !== "undefined"
          ? `${window.location.pathname}${window.location.search}${window.location.hash}`
          : "",
      resetKeys: Array.isArray(this.props.resetKeys) ? this.props.resetKeys : [],
      componentStack: errorInfo?.componentStack || "",
    });
    this.props.onError?.(error, errorInfo);
  }

  componentDidUpdate(prevProps) {
    if (!this.state.hasError) {
      return;
    }

    const previousResetKeys = Array.isArray(prevProps.resetKeys) ? prevProps.resetKeys : [];
    const nextResetKeys = Array.isArray(this.props.resetKeys) ? this.props.resetKeys : [];

    if (resetKeysChanged(previousResetKeys, nextResetKeys)) {
      this.setState({
        hasError: false,
        error: null,
      });
    }
  }

  handleRetry() {
    this.setState({
      hasError: false,
      error: null,
    });
    this.props.onRetry?.();
  }

  render() {
    if (this.state.hasError) {
      if (typeof this.props.fallbackRender === "function") {
        return this.props.fallbackRender({
          error: this.state.error,
          retry: this.handleRetry,
        });
      }

      const title = this.props.title || "Something went wrong";
      const description =
        this.props.description ||
        "The application hit an unexpected error. Refresh the page to try again.";
      const inline = this.props.inline === true;
      const wrapperClassName = inline ? "glassPanel pageStack pageStackNarrow" : "authPage";
      const cardClassName = inline ? "" : "authCard";

      return (
        <div className={wrapperClassName}>
          <div className={cardClassName}>
            <h1>{title}</h1>
            <p className={inline ? "helperText" : "authSubtitle"}>
              {description}
            </p>
            {this.props.showRetry !== false ? (
              <button
                type="button"
                className="primaryButton"
                onClick={this.handleRetry}
                style={{ marginTop: 16 }}
              >
                {this.props.retryLabel || "Retry"}
              </button>
            ) : null}
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
