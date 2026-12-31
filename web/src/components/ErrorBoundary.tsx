import { Component, type ErrorInfo, type ReactNode } from 'react';
import { Button } from './ui';

interface Props {
  children: ReactNode;
  resetKey?: string;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || 'Unexpected rendering error' };
  }

  componentDidUpdate(prevProps: Props): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, message: '' });
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('UI ErrorBoundary caught:', error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="p-6 rounded-[12px] border border-[#E6B8B3] bg-madder-light/50 text-ink space-y-3 my-6">
          <h2 className="font-serif font-bold text-[22px] text-madder">This view hit an unexpected error</h2>
          <p className="text-[14px] text-ink2 font-mono">{this.state.message}</p>
          <Button variant="danger" size="sm" onClick={() => this.setState({ hasError: false, message: '' })}>
            Retry view
          </Button>
        </div>
      );
    }
    return this.props.children;
  }
}
