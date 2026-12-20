/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

// CanvasChartViews.cs 0.1

// the network data is null until 'DataSetNetwork' ( checked with 'netPredict == null' )
#nullable disable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Media.Media3D;
using System.Windows.Shapes;
using Brush = System.Windows.Media.Brush;
using Brushes = System.Windows.Media.Brushes;
using Color = System.Windows.Media.Color;
using Point = System.Windows.Point;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// The views of a 'CanvasChart' ( 20.12.26 ). 'Curve' is the chart like before.
    /// </summary>
    public enum ChartKind
    {
        /// <summary>
        /// the curve like before: one input to one output
        /// </summary>
        Curve,
        /// <summary>
        /// every pattern as point: target to prediction, a good network lies on the diagonal
        /// </summary>
        Parity,
        /// <summary>
        /// one input runs, the others stand on fixed values ( sliders in the window )
        /// </summary>
        Slice,
        /// <summary>
        /// two inputs as area, the output as color
        /// </summary>
        Heatmap,
        /// <summary>
        /// two inputs as area, the output as height, turn it with the mouse
        /// </summary>
        Surface3D,
        /// <summary>
        /// one small heat map for every pair of inputs ( up to 6 inputs )
        /// </summary>
        PairMatrix,
        /// <summary>
        /// every input, the target and the prediction as vertical axle, every pattern a line
        /// </summary>
        ParallelCoordinates

    }   // end: ChartKind

    /// <summary>
    /// The views for more than one input ( 20.12.26 ): chosen with the right mouse
    /// button on the 'Canvas' or in the window. The chart gets the patterns and the
    /// predict function of the network ( 'DataSetNetwork' ) and calculates slices,
    /// heat maps and surfaces itself. Without them only the curve is shown.
    /// <para>Created:      20.12.26.</para>
    /// <para>Last edit:    20.12.26.</para>
    /// </summary>
    public partial class CanvasChart
    {
        /// <summary>
        /// the chosen view, 'Curve' is the chart like before
        /// </summary>
        public ChartKind chartKind = ChartKind.Curve;
        /// <summary>
        /// input shown on the x-axle of the new views
        /// </summary>
        public int kindInputX = 0;
        /// <summary>
        /// input shown on the y-axle of heat map and surface
        /// </summary>
        public int kindInputY = 1;
        /// <summary>
        /// output shown by the new views
        /// </summary>
        public int kindOutput = 0;
        /// <summary>
        /// While the network learns the views must not call 'Predict': the menu and the sliders are locked.
        /// </summary>
        public bool kindLocked = false;
        /// <summary>
        /// fixed values of the inputs that are not on an axle ( start: mean of the patterns )
        /// </summary>
        public double[ ] sliceValues = Array.Empty<double>( );

        double[ ][ ] netInputs;
        double[ ][ ] netTargets;
        Func<double[ ], double[ ]> netPredict;
        double yaw = 35;
        double pitch = 25;
        Canvas plotLayer;
        PerspectiveCamera camera;
        Point dragStart;
        bool dragging = false;
        bool menuReady = false;

        /// <summary>
        /// Gives the chart the patterns and the predict function of the network. The
        /// new views calculate with it. 'DataClear' removes them again.
        /// </summary>
        /// <param name="inputs">input patterns</param>
        /// <param name="targets">output patterns ( targets )</param>
        /// <param name="predict">predict function of the network</param>
        /// <param name="inputX">input for the x-axle when the number of inputs changed</param>
        /// <param name="output">output when the number of outputs changed</param>
        public void DataSetNetwork( double[ ][ ] inputs, double[ ][ ] targets,
            Func<double[ ], double[ ]> predict, int inputX = 0, int output = 0 )
        {
            if ( ( inputs == null ) || ( targets == null ) || ( predict == null )
                || ( inputs.Length < 1 ) || ( inputs.Length != targets.Length ) )
                return;
            bool newInputs = ( netInputs == null ) || ( netInputs[ 0 ].Length != inputs[ 0 ].Length );
            bool newOutputs = ( netTargets == null ) || ( netTargets[ 0 ].Length != targets[ 0 ].Length );
            netInputs = inputs;
            netTargets = targets;
            netPredict = predict;
            int nIn = inputs[ 0 ].Length;
            if ( newInputs )
            {   // other dimension: start values again
                kindInputX = Math.Clamp( inputX, 0, nIn - 1 );
                kindInputY = ( nIn > 1 ) ? ( ( kindInputX == 0 ) ? 1 : 0 ) : 0;
                SliceToMean( );

            }   // end: other dimension
            if ( newOutputs )
                kindOutput = Math.Clamp( output, 0, targets[ 0 ].Length - 1 );

        }   // end: DataSetNetwork

        /// <summary>
        /// Sets the fixed values of all inputs to the mean of the patterns.
        /// </summary>
        public void SliceToMean( )
        {
            if ( netInputs == null )
                return;
            int nIn = netInputs[ 0 ].Length;
            sliceValues = new double[ nIn ];
            for ( int pos = 0; pos < nIn; pos++ )
                sliceValues[ pos ] = netInputs.Average( p => p[ pos ] );

        }   // end: SliceToMean

        // ------------------------------------     menu on the 'Canvas'

        /// <summary>
        /// Gives both 'Canvas' ( small chart and window ) the menu of the views.
        /// The items are built when the menu opens.
        /// </summary>
        void InitKindMenu( )
        {
            if ( menuReady )
                return;
            foreach ( Canvas target in new[ ] { drawArea, _canvasWindowCanvas } )
            {
                ContextMenu menu = new( );
                menu.Opened += ( s, e ) => FillKindMenu( menu );
                target.ContextMenu = menu;

            }
            menuReady = true;

        }   // end: InitKindMenu

        /// <summary>
        /// Builds the items of the menu with the actual state.
        /// </summary>
        /// <param name="menu">the menu to fill</param>
        void FillKindMenu( ContextMenu menu )
        {
            menu.Items.Clear( );
            bool data = ( netPredict != null );
            int nIn = data ? netInputs[ 0 ].Length : 0;
            int nOut = data ? netTargets[ 0 ].Length : 0;
            if ( kindLocked )
                menu.Items.Add( new MenuItem { Header = "( locked while the network learns )", IsEnabled = false } );
            else if ( !data )
                menu.Items.Add( new MenuItem { Header = "( the new views after 'predict' )", IsEnabled = false } );
            foreach ( ChartKind kind in Enum.GetValues( typeof( ChartKind ) ) )
            {
                bool needs2 = ( kind == ChartKind.Heatmap ) || ( kind == ChartKind.Surface3D ) || ( kind == ChartKind.PairMatrix );
                MenuItem item = new( )
                {
                    Header = KindName( kind ),
                    IsCheckable = true,
                    IsChecked = ( chartKind == kind ),
                    IsEnabled = !kindLocked && ( ( kind == ChartKind.Curve ) || ( data && ( !needs2 || ( nIn > 1 ) ) ) )
                };
                ChartKind chosen = kind;
                item.Click += ( s, e ) => { chartKind = chosen; RedrawAll( ); };
                menu.Items.Add( item );

            }
            if ( !data || kindLocked )
                return;
            menu.Items.Add( new Separator( ) );
            menu.Items.Add( NumberMenu( "input x-axle", nIn, kindInputX, v => kindInputX = v ) );
            if ( nIn > 1 )
                menu.Items.Add( NumberMenu( "input y-axle", nIn, kindInputY, v => kindInputY = v ) );
            menu.Items.Add( NumberMenu( "output", nOut, kindOutput, v => kindOutput = v ) );
            MenuItem mean = new( ) { Header = "fixed inputs: mean of the patterns" };
            mean.Click += ( s, e ) => { SliceToMean( ); RedrawAll( ); };
            menu.Items.Add( mean );

        }   // end: FillKindMenu

        /// <summary>
        /// A sub menu to choose a number ( input or output node ).
        /// </summary>
        MenuItem NumberMenu( string header, int count, int actual, Action<int> set )
        {
            MenuItem parent = new( ) { Header = $"{header}: {actual}" };
            for ( int pos = 0; pos < count; pos++ )
            {
                int chosen = pos;
                MenuItem item = new( ) { Header = pos.ToString( ), IsCheckable = true, IsChecked = ( pos == actual ) };
                item.Click += ( s, e ) => { set( chosen ); RedrawAll( ); };
                parent.Items.Add( item );

            }
            return ( parent );

        }   // end: NumberMenu

        /// <summary>
        /// English name of a view for the menu and the title.
        /// </summary>
        static string KindName( ChartKind kind ) => kind switch
        {
            ChartKind.Curve => "curve ( like before )",
            ChartKind.Parity => "target to prediction",
            ChartKind.Slice => "slice ( other inputs fixed )",
            ChartKind.Heatmap => "heat map ( two inputs )",
            ChartKind.Surface3D => "3D surface ( two inputs )",
            ChartKind.PairMatrix => "matrix of input pairs",
            ChartKind.ParallelCoordinates => "parallel coordinates",
            _ => kind.ToString( )
        };

        /// <summary>
        /// Draws the small chart and, if it is open, the window again.
        /// </summary>
        void RedrawAll( )
        {
            ShowChart( );
            if ( IsVisible )
                ShowWindow( );

        }   // end: RedrawAll

        // ------------------------------------     drawing the views

        /// <summary>
        /// Draws the chosen view into the given 'Canvas'.
        /// </summary>
        /// <param name="target">small 'Canvas' or the one of the window</param>
        /// <param name="large">true for the window ( sliders, finer grids )</param>
        /// <returns>false: the curve like before has to be drawn</returns>
        bool ShowKind( Canvas target, bool large )
        {
            if ( ( chartKind == ChartKind.Curve ) || ( netPredict == null ) )
                return ( false );
            target.Children.Clear( );
            double w = double.IsNaN( target.Width ) ? target.ActualWidth : target.Width;
            double h = double.IsNaN( target.Height ) ? target.ActualHeight : target.Height;
            Canvas layer = new( ) { Width = w, Height = h };
            target.Children.Add( layer );
            if ( large )
                plotLayer = layer;
            DrawPlot( layer, w, h, large );
            if ( large )
                AddSliders( target, w, h );
            return ( true );

        }   // end: ShowKind

        /// <summary>
        /// Draws only the plot ( after a slider moved, the sliders stay ).
        /// </summary>
        void DrawPlot( Canvas layer, double w, double h, bool large )
        {
            layer.Children.Clear( );
            try
            {
                int nIn = netInputs[ 0 ].Length;
                bool needs2 = ( chartKind == ChartKind.Heatmap ) || ( chartKind == ChartKind.Surface3D ) || ( chartKind == ChartKind.PairMatrix );
                if ( needs2 && ( nIn < 2 ) )
                {   // one input: the slice instead
                    Text( layer, 10, h - 22, "one input only: shown as slice", 10 );
                    DrawSlice( layer, w, h, large );
                    return;

                }   // end: one input
                if ( needs2 && ( kindInputX == kindInputY ) )
                    kindInputY = ( kindInputX + 1 ) % nIn;
                switch ( chartKind )
                {
                    case ChartKind.Parity: DrawParity( layer, w, h, large ); break;
                    case ChartKind.Slice: DrawSlice( layer, w, h, large ); break;
                    case ChartKind.Heatmap: DrawHeatmap( layer, w, h, large ); break;
                    case ChartKind.Surface3D: DrawSurface( layer, w, h, large ); break;
                    case ChartKind.PairMatrix: DrawPairMatrix( layer, w, h, large ); break;
                    case ChartKind.ParallelCoordinates: DrawParallel( layer, w, h, large ); break;

                }   // end: switch

            }
            catch ( Exception ex )
            {   // a view must not end the program
                layer.Children.Clear( );
                Text( layer, 10, 10, $"view not possible: {ex.Message}", 11 );

            }   // end: catch

        }   // end: DrawPlot

        /// <summary>
        /// Prediction of the chosen output at one point.
        /// </summary>
        double PredictAt( double[ ] point ) => netPredict( point )[ kindOutput ];

        /// <summary>
        /// The fixed values with the given inputs set.
        /// </summary>
        double[ ] PointWith( params (int pos, double value)[ ] set )
        {
            double[ ] point = ( double[ ] )sliceValues.Clone( );
            foreach ( var ( pos, value ) in set )
                point[ pos ] = value;
            return ( point );

        }   // end: PointWith

        /// <summary>
        /// Smallest and biggest value, a span of 0 is widened.
        /// </summary>
        static (double min, double max) Range( IEnumerable<double> values )
        {
            double min = double.MaxValue, max = double.MinValue;
            foreach ( double v in values )
                if ( !double.IsNaN( v ) && !double.IsInfinity( v ) )
                {
                    min = Math.Min( min, v );
                    max = Math.Max( max, v );

                }
            if ( min > max )
                return ( 0, 1 );
            if ( ( max - min ) < 1e-12 )
                return ( min - 0.5, max + 0.5 );
            return ( min, max );

        }   // end: Range

        /// <summary>
        /// Range of one input over the patterns.
        /// </summary>
        (double min, double max) InputRange( int pos ) => Range( netInputs.Select( p => p[ pos ] ) );

        /// <summary>
        /// Color of a value between 0 and 1 ( dark blue, blue green, yellow ).
        /// </summary>
        static Color ColorOf( double t )
        {
            if ( double.IsNaN( t ) )
                return ( Colors.Gray );
            t = Math.Clamp( t, 0, 1 );
            Color[ ] stops = { Color.FromRgb( 68, 1, 84 ), Color.FromRgb( 59, 82, 139 ), Color.FromRgb( 33, 145, 140 ),
                Color.FromRgb( 94, 201, 98 ), Color.FromRgb( 253, 231, 37 ) };
            double scaled = t * ( stops.Length - 1 );
            int low = Math.Min( ( int )scaled, stops.Length - 2 );
            double f = scaled - low;
            Color a = stops[ low ], b = stops[ low + 1 ];
            return ( Color.FromRgb( ( byte )( a.R + ( ( b.R - a.R ) * f ) ), ( byte )( a.G + ( ( b.G - a.G ) * f ) ),
                ( byte )( a.B + ( ( b.B - a.B ) * f ) ) ) );

        }   // end: ColorOf

        // ------------------------------------     small drawing helpers

        static void DrawLine( Canvas c, double x1, double y1, double x2, double y2, Brush brush, double thickness = 1 )
        {
            c.Children.Add( new Line { X1 = x1, Y1 = y1, X2 = x2, Y2 = y2, Stroke = brush, StrokeThickness = thickness } );

        }   // end: DrawLine

        static void Text( Canvas c, double x, double y, string text, double size = 10, bool bold = false )
        {
            TextBlock block = new( ) { Text = text, FontSize = size, FontWeight = bold ? FontWeights.Bold : FontWeights.Normal };
            Canvas.SetLeft( block, x );
            Canvas.SetTop( block, y );
            c.Children.Add( block );

        }   // end: Text

        static void Dot( Canvas c, double x, double y, double size, Brush fill, string tip, double opacity = 1 )
        {
            Ellipse dot = new( ) { Width = size, Height = size, Fill = fill, Stroke = Brushes.Gray, StrokeThickness = 0.5,
                Opacity = opacity, ToolTip = tip };
            Canvas.SetLeft( dot, x - ( size / 2 ) );
            Canvas.SetTop( dot, y - ( size / 2 ) );
            c.Children.Add( dot );

        }   // end: Dot

        /// <summary>
        /// Plot area inside the 'Canvas' and the frame with the axle values.
        /// </summary>
        static Rect Frame( Canvas c, double w, double h, string title, string xName, string yName,
            (double min, double max) xr, (double min, double max) yr, bool large, double rightSpace = 0 )
        {
            double fs = large ? 12 : 9;
            Rect r = new( w * ( large ? 0.09 : 0.13 ), h * ( large ? 0.07 : 0.14 ),
                w * ( large ? 0.86 : 0.84 ) - rightSpace, h * ( large ? 0.83 : 0.70 ) );
            Text( c, r.Left, 0, title, large ? 14 : 10, true );
            c.Children.Add( new Rectangle { Width = r.Width, Height = r.Height, Stroke = Brushes.Black, StrokeThickness = 1,
                Margin = new Thickness( r.Left, r.Top, 0, 0 ) } );
            Text( c, r.Left, r.Bottom + 1, Short( xr.min ), fs );
            Text( c, r.Right - ( fs * 4 ), r.Bottom + 1, Short( xr.max ), fs );
            Text( c, r.Left + ( r.Width / 2 ) - 20, r.Bottom + 1, xName, fs, true );
            Text( c, 1, r.Bottom - fs - 2, Short( yr.min ), fs );
            Text( c, 1, r.Top, Short( yr.max ), fs );
            Text( c, 1, r.Top + ( r.Height / 2 ) - fs, yName, fs, true );
            return ( r );

        }   // end: Frame

        static string Short( double v ) => ( Math.Abs( v ) >= 1e5 ) || ( ( Math.Abs( v ) < 1e-3 ) && ( v != 0 ) )
            ? v.ToString( "0.##E0" ) : v.ToString( "0.###" );

        static double MapX( Rect r, double v, (double min, double max) range ) => r.Left + ( r.Width * ( v - range.min ) / ( range.max - range.min ) );

        static double MapY( Rect r, double v, (double min, double max) range ) => r.Bottom - ( r.Height * ( v - range.min ) / ( range.max - range.min ) );

        // ------------------------------------     the views

        /// <summary>
        /// Every pattern as point: target to prediction, the diagonal is the perfect network.
        /// </summary>
        void DrawParity( Canvas c, double w, double h, bool large )
        {
            int n = netInputs.Length, step = Math.Max( 1, n / 2000 );
            double[ ] target = netTargets.Select( p => p[ kindOutput ] ).ToArray( );
            double[ ] pred = netInputs.Select( p => PredictAt( p ) ).ToArray( );
            var range = Range( target.Concat( pred ) );
            double meanError = target.Zip( pred, ( a, b ) => Math.Abs( a - b ) ).Average( );
            Rect r = Frame( c, w, h, $"output {kindOutput}: target to prediction, mean |error| {Short( meanError )}",
                "target", "predict", range, range, large );
            DrawLine( c, r.Left, r.Bottom, r.Right, r.Top, Brushes.Gray, 1 );
            for ( int pos = 0; pos < n; pos += step )
                Dot( c, MapX( r, target[ pos ], range ), MapY( r, pred[ pos ], range ), large ? 7 : 5, Brushes.Blue,
                    $"pattern {pos}: target {target[ pos ]}, predict {pred[ pos ]}", 0.7 );

        }   // end: DrawParity

        /// <summary>
        /// One input runs, the others stand on 'sliceValues'; the patterns near the slice are stronger.
        /// </summary>
        void DrawSlice( Canvas c, double w, double h, bool large )
        {
            int nIn = netInputs[ 0 ].Length, steps = large ? 161 : 81;
            var xr = InputRange( kindInputX );
            double[ ] xs = Enumerable.Range( 0, steps ).Select( i => xr.min + ( ( xr.max - xr.min ) * i / ( steps - 1 ) ) ).ToArray( );
            double[ ] ys = xs.Select( x => PredictAt( PointWith( ( kindInputX, x ) ) ) ).ToArray( );
            var yr = Range( ys.Concat( netTargets.Select( p => p[ kindOutput ] ) ) );
            string fixedText = string.Join( ", ", Enumerable.Range( 0, nIn ).Where( i => i != kindInputX ).Take( 6 )
                .Select( i => $"in{i} = {Short( sliceValues[ i ] )}" ) );
            Rect r = Frame( c, w, h, $"slice: input {kindInputX} to output {kindOutput}", $"in{kindInputX}", $"out{kindOutput}", xr, yr, large, SliderSpace( large ) );
            if ( fixedText != "" )
                Text( c, r.Left + 4, r.Top + 2, "fixed: " + fixedText + ( ( nIn > 7 ) ? " ..." : "" ), large ? 11 : 8 );
            // the patterns, near the slice stronger
            double[ ] spans = Enumerable.Range( 0, nIn ).Select( i => { var q = InputRange( i ); return ( q.max - q.min ); } ).ToArray( );
            for ( int pos = 0; pos < netInputs.Length; pos++ )
            {
                double d = 0;
                for ( int i = 0; i < nIn; i++ )
                    if ( i != kindInputX )
                        d += Math.Pow( ( netInputs[ pos ][ i ] - sliceValues[ i ] ) / spans[ i ], 2 );
                Dot( c, MapX( r, netInputs[ pos ][ kindInputX ], xr ), MapY( r, netTargets[ pos ][ kindOutput ], yr ), large ? 7 : 5,
                    Brushes.Orange, $"pattern {pos}: in{kindInputX} {netInputs[ pos ][ kindInputX ]}, target {netTargets[ pos ][ kindOutput ]}",
                    Math.Max( 0.15, Math.Exp( -d * 20 ) ) );

            }
            Polyline curve = new( ) { Stroke = Brushes.Blue, StrokeThickness = large ? 2 : 1.5 };
            for ( int i = 0; i < steps; i++ )
                curve.Points.Add( new Point( MapX( r, xs[ i ], xr ), MapY( r, ys[ i ], yr ) ) );
            c.Children.Add( curve );

        }   // end: DrawSlice

        /// <summary>
        /// Grid of predictions over two inputs as bitmap, the others on 'sliceValues'.
        /// </summary>
        double[ , ] Grid( int ix, int iy, int g, out (double min, double max) xr, out (double min, double max) yr )
        {
            xr = InputRange( ix );
            yr = InputRange( iy );
            double[ , ] values = new double[ g, g ];
            for ( int a = 0; a < g; a++ )
                for ( int b = 0; b < g; b++ )
                {
                    double x = xr.min + ( ( xr.max - xr.min ) * a / ( g - 1 ) );
                    double y = yr.min + ( ( yr.max - yr.min ) * b / ( g - 1 ) );
                    values[ a, b ] = PredictAt( PointWith( ( ix, x ), ( iy, y ) ) );

                }
            return ( values );

        }   // end: Grid

        /// <summary>
        /// Bitmap of a grid, y upwards.
        /// </summary>
        static Image GridImage( double[ , ] values, (double min, double max) vr, Rect r )
        {
            int g = values.GetLength( 0 );
            WriteableBitmap bmp = new( g, g, 96, 96, PixelFormats.Bgra32, null );
            byte[ ] pixels = new byte[ g * g * 4 ];
            for ( int a = 0; a < g; a++ )
                for ( int b = 0; b < g; b++ )
                {
                    Color col = ColorOf( ( values[ a, b ] - vr.min ) / ( vr.max - vr.min ) );
                    int p = ( ( ( g - 1 - b ) * g ) + a ) * 4;
                    pixels[ p ] = col.B;
                    pixels[ p + 1 ] = col.G;
                    pixels[ p + 2 ] = col.R;
                    pixels[ p + 3 ] = 255;

                }
            bmp.WritePixels( new Int32Rect( 0, 0, g, g ), pixels, g * 4, 0 );
            Image img = new( ) { Source = bmp, Width = r.Width, Height = r.Height, Stretch = Stretch.Fill };
            RenderOptions.SetBitmapScalingMode( img, BitmapScalingMode.Linear );
            Canvas.SetLeft( img, r.Left );
            Canvas.SetTop( img, r.Top );
            return ( img );

        }   // end: GridImage

        /// <summary>
        /// Color bar with the values at the right side.
        /// </summary>
        static void ColorBar( Canvas c, Rect r, (double min, double max) vr, bool large )
        {
            double x = r.Right + 8, wBar = large ? 16 : 8;
            LinearGradientBrush brush = new( ) { StartPoint = new Point( 0, 1 ), EndPoint = new Point( 0, 0 ) };
            for ( int i = 0; i <= 4; i++ )
                brush.GradientStops.Add( new GradientStop( ColorOf( i / 4.0 ), i / 4.0 ) );
            Rectangle bar = new( ) { Width = wBar, Height = r.Height, Fill = brush };
            Canvas.SetLeft( bar, x );
            Canvas.SetTop( bar, r.Top );
            c.Children.Add( bar );
            Text( c, x + wBar + 2, r.Top - 2, Short( vr.max ), large ? 11 : 8 );
            Text( c, x + wBar + 2, r.Bottom - ( large ? 14 : 10 ), Short( vr.min ), large ? 11 : 8 );

        }   // end: ColorBar

        /// <summary>
        /// Two inputs as area, the output as color, the patterns with the color of their target.
        /// </summary>
        void DrawHeatmap( Canvas c, double w, double h, bool large )
        {
            int g = large ? 81 : 41;
            double[ , ] values = Grid( kindInputX, kindInputY, g, out var xr, out var yr );
            var vr = Range( values.Cast<double>( ).Concat( netTargets.Select( p => p[ kindOutput ] ) ) );
            Rect r = Frame( c, w, h, $"heat map: output {kindOutput} over input {kindInputX} and {kindInputY}",
                $"in{kindInputX}", $"in{kindInputY}", xr, yr, large, ( large ? 70 : 40 ) + SliderSpace( large ) );
            c.Children.Add( GridImage( values, vr, r ) );
            ColorBar( c, r, vr, large );
            for ( int pos = 0; pos < netInputs.Length; pos++ )
            {
                double t = netTargets[ pos ][ kindOutput ];
                Ellipse dot = new( ) { Width = large ? 8 : 5, Height = large ? 8 : 5, Stroke = Brushes.White, StrokeThickness = 1,
                    Fill = new SolidColorBrush( ColorOf( ( t - vr.min ) / ( vr.max - vr.min ) ) ),
                    ToolTip = $"pattern {pos}: in{kindInputX} {netInputs[ pos ][ kindInputX ]}, in{kindInputY} {netInputs[ pos ][ kindInputY ]}, target {t}" };
                Canvas.SetLeft( dot, MapX( r, netInputs[ pos ][ kindInputX ], xr ) - ( dot.Width / 2 ) );
                Canvas.SetTop( dot, MapY( r, netInputs[ pos ][ kindInputY ], yr ) - ( dot.Height / 2 ) );
                c.Children.Add( dot );

            }

        }   // end: DrawHeatmap

        /// <summary>
        /// Two inputs as area, the output as height and color; turn it with the left mouse button.
        /// </summary>
        void DrawSurface( Canvas c, double w, double h, bool large )
        {
            int g = large ? 51 : 31;
            double[ , ] values = Grid( kindInputX, kindInputY, g, out var xr, out var yr );
            var vr = Range( values.Cast<double>( ) );
            Rect r = new( 0, large ? 26 : 16, w - SliderSpace( large ), h - ( large ? 26 : 16 ) );
            Text( c, 4, 0, $"3D: output {kindOutput} over in{kindInputX} ( x ) and in{kindInputY} ( depth ), "
                + $"height {Short( vr.min )} ... {Short( vr.max )}; drag to turn", large ? 14 : 9, true );
            MeshGeometry3D mesh = new( );
            for ( int a = 0; a < g; a++ )
                for ( int b = 0; b < g; b++ )
                {
                    double t = ( values[ a, b ] - vr.min ) / ( vr.max - vr.min );
                    mesh.Positions.Add( new Point3D( ( 2.0 * a / ( g - 1 ) ) - 1, ( t * 1.4 ) - 0.7, 1 - ( 2.0 * b / ( g - 1 ) ) ) );
                    mesh.TextureCoordinates.Add( new Point( t, 0.5 ) );

                }
            for ( int a = 0; a < ( g - 1 ); a++ )
                for ( int b = 0; b < ( g - 1 ); b++ )
                {
                    int p0 = ( a * g ) + b, p1 = ( ( a + 1 ) * g ) + b, p2 = p0 + 1, p3 = p1 + 1;
                    foreach ( int idx in new[ ] { p0, p1, p2, p2, p1, p3 } )
                        mesh.TriangleIndices.Add( idx );

                }
            LinearGradientBrush brush = new( ) { MappingMode = BrushMappingMode.Absolute, StartPoint = new Point( 0, 0 ), EndPoint = new Point( 1, 0 ) };
            for ( int i = 0; i <= 4; i++ )
                brush.GradientStops.Add( new GradientStop( ColorOf( i / 4.0 ), i / 4.0 ) );
            GeometryModel3D surface = new( mesh, new DiffuseMaterial( brush ) ) { BackMaterial = new DiffuseMaterial( brush ) };
            // the floor frame
            MeshGeometry3D floor = new( );
            foreach ( var ( x, z ) in new[ ] { ( -1.0, -1.0 ), ( 1.0, -1.0 ), ( 1.0, 1.0 ), ( -1.0, 1.0 ) } )
                floor.Positions.Add( new Point3D( x, -0.72, z ) );
            foreach ( int idx in new[ ] { 0, 1, 2, 0, 2, 3 } )
                floor.TriangleIndices.Add( idx );
            GeometryModel3D floorModel = new( floor, new DiffuseMaterial( new SolidColorBrush( Color.FromArgb( 60, 0, 0, 0 ) ) ) )
                { BackMaterial = new DiffuseMaterial( new SolidColorBrush( Color.FromArgb( 60, 0, 0, 0 ) ) ) };
            Model3DGroup group = new( );
            group.Children.Add( new AmbientLight( Color.FromRgb( 110, 110, 110 ) ) );
            group.Children.Add( new DirectionalLight( Colors.White, new Vector3D( -0.5, -1, -0.7 ) ) );
            group.Children.Add( floorModel );
            group.Children.Add( surface );
            camera = new PerspectiveCamera( ) { FieldOfView = 45, UpDirection = new Vector3D( 0, 1, 0 ) };
            SetCamera( );
            Viewport3D view = new( ) { Width = r.Width, Height = r.Height, Camera = camera, ClipToBounds = true };
            view.Children.Add( new ModelVisual3D { Content = group } );
            Border hit = new( ) { Width = r.Width, Height = r.Height, Background = Brushes.Transparent, Child = view };
            hit.MouseLeftButtonDown += ( s, e ) => { dragStart = e.GetPosition( hit ); dragging = true; hit.CaptureMouse( ); };
            hit.MouseLeftButtonUp += ( s, e ) => { dragging = false; hit.ReleaseMouseCapture( ); };
            hit.MouseMove += ( s, e ) =>
            {
                if ( !dragging )
                    return;
                Point now = e.GetPosition( hit );
                yaw -= ( now.X - dragStart.X ) * 0.5;
                pitch = Math.Clamp( pitch + ( ( now.Y - dragStart.Y ) * 0.5 ), -80, 80 );
                dragStart = now;
                SetCamera( );
            };
            Canvas.SetLeft( hit, r.Left );
            Canvas.SetTop( hit, r.Top );
            c.Children.Add( hit );

        }   // end: DrawSurface

        /// <summary>
        /// Places the camera on a ball around the surface ( 'yaw', 'pitch' in degrees ).
        /// </summary>
        void SetCamera( )
        {
            if ( camera == null )
                return;
            double y = yaw * Math.PI / 180, p = pitch * Math.PI / 180, d = 4.8;
            Point3D pos = new( d * Math.Cos( p ) * Math.Sin( y ), d * Math.Sin( p ), d * Math.Cos( p ) * Math.Cos( y ) );
            camera.Position = pos;
            camera.LookDirection = new Vector3D( -pos.X, -pos.Y, -pos.Z );

        }   // end: SetCamera

        /// <summary>
        /// One small heat map for every pair of the first 6 inputs, one color scale for all.
        /// </summary>
        void DrawPairMatrix( Canvas c, double w, double h, bool large )
        {
            int nIn = Math.Min( 6, netInputs[ 0 ].Length ), g = large ? 41 : 17;
            var pairs = new List<(int a, int b)>( );
            for ( int a = 0; a < nIn; a++ )
                for ( int b = a + 1; b < nIn; b++ )
                    pairs.Add( ( a, b ) );
            var grids = pairs.Select( p => Grid( p.a, p.b, g, out _, out _ ) ).ToList( );
            var vr = Range( grids.SelectMany( v => v.Cast<double>( ) ) );
            int cols = ( int )Math.Ceiling( Math.Sqrt( pairs.Count ) ), rows = ( int )Math.Ceiling( pairs.Count / ( double )cols );
            double top = large ? 26 : 16, barSpace = large ? 70 : 40;
            Text( c, 4, 0, $"input pairs, output {kindOutput} as color ( {Short( vr.min )} ... {Short( vr.max )} ), other inputs fixed"
                + ( ( netInputs[ 0 ].Length > 6 ) ? ", first 6 inputs" : "" ), large ? 14 : 9, true );
            double cw = ( w - barSpace ) / cols, ch = ( h - top ) / rows;
            for ( int k = 0; k < pairs.Count; k++ )
            {
                Rect cell = new( ( ( k % cols ) * cw ) + 3, top + ( ( k / cols ) * ch ) + 3, cw - 6, ch - ( large ? 20 : 14 ) );
                c.Children.Add( GridImage( grids[ k ], vr, cell ) );
                Text( c, cell.Left, cell.Bottom, $"x: in{pairs[ k ].a}, y: in{pairs[ k ].b}", large ? 11 : 7 );
                var xr = InputRange( pairs[ k ].a );
                var yr = InputRange( pairs[ k ].b );
                for ( int pos = 0; pos < netInputs.Length; pos += Math.Max( 1, netInputs.Length / 300 ) )
                    Dot( c, MapX( cell, netInputs[ pos ][ pairs[ k ].a ], xr ), MapY( cell, netInputs[ pos ][ pairs[ k ].b ], yr ),
                        large ? 4 : 2, Brushes.White, $"pattern {pos}", 0.8 );

            }
            ColorBar( c, new Rect( w - barSpace, top + 3, 0, h - top - 20 ), vr, large );

        }   // end: DrawPairMatrix

        /// <summary>
        /// Every input, the target and the prediction as vertical axle; every pattern a line,
        /// colored by its error ( green small, red big ).
        /// </summary>
        void DrawParallel( Canvas c, double w, double h, bool large )
        {
            int nIn = netInputs[ 0 ].Length, n = netInputs.Length, step = Math.Max( 1, n / 400 );
            double[ ] target = netTargets.Select( p => p[ kindOutput ] ).ToArray( );
            double[ ] pred = netInputs.Select( p => PredictAt( p ) ).ToArray( );
            var outRange = Range( target.Concat( pred ) );
            var ranges = Enumerable.Range( 0, nIn ).Select( i => InputRange( i ) ).Append( outRange ).Append( outRange ).ToArray( );
            string[ ] names = Enumerable.Range( 0, nIn ).Select( i => $"in{i}" ).Append( $"target{kindOutput}" ).Append( "predict" ).ToArray( );
            double top = large ? 40 : 22, bottom = h - ( large ? 30 : 20 ), left = large ? 40 : 20, right = w - ( large ? 40 : 20 );
            Text( c, 4, 0, $"parallel coordinates, output {kindOutput}, line color = error ( green small, red big )", large ? 14 : 9, true );
            int axes = ranges.Length;
            double X( int i ) => left + ( ( right - left ) * i / ( axes - 1 ) );
            double Y( int i, double v ) => bottom - ( ( bottom - top ) * ( v - ranges[ i ].min ) / ( ranges[ i ].max - ranges[ i ].min ) );
            double maxErr = Math.Max( 1e-12, target.Zip( pred, ( a, b ) => Math.Abs( a - b ) ).Max( ) );
            for ( int pos = 0; pos < n; pos += step )
            {
                double e = Math.Abs( target[ pos ] - pred[ pos ] ) / maxErr;
                Polyline line = new( ) { Stroke = new SolidColorBrush( Color.FromRgb( ( byte )( 255 * e ), ( byte )( 160 * ( 1 - e ) ), 40 ) ),
                    StrokeThickness = 1, Opacity = 0.55, ToolTip = $"pattern {pos}: target {target[ pos ]}, predict {pred[ pos ]}" };
                for ( int i = 0; i < nIn; i++ )
                    line.Points.Add( new Point( X( i ), Y( i, netInputs[ pos ][ i ] ) ) );
                line.Points.Add( new Point( X( nIn ), Y( nIn, target[ pos ] ) ) );
                line.Points.Add( new Point( X( nIn + 1 ), Y( nIn + 1, pred[ pos ] ) ) );
                c.Children.Add( line );

            }
            for ( int i = 0; i < axes; i++ )
            {   // the axles on top of the lines
                DrawLine( c, X( i ), top, X( i ), bottom, Brushes.Black, 1 );
                Text( c, X( i ) - 12, bottom + 2, names[ i ], large ? 11 : 7, true );
                Text( c, X( i ) + 2, top - ( large ? 15 : 10 ), Short( ranges[ i ].max ), large ? 10 : 6 );
                Text( c, X( i ) + 2, bottom - ( large ? 14 : 9 ), Short( ranges[ i ].min ), large ? 10 : 6 );

            }   // end: the axles

        }   // end: DrawParallel

        // ------------------------------------     sliders in the window

        /// <summary>
        /// The inputs that get a slider: not on an axle of the actual view.
        /// </summary>
        List<int> FreeInputs( )
        {
            if ( ( netInputs == null ) || ( chartKind == ChartKind.Parity ) || ( chartKind == ChartKind.ParallelCoordinates ) )
                return ( new List<int>( ) );
            int nIn = netInputs[ 0 ].Length;
            if ( chartKind == ChartKind.PairMatrix )
                return ( Enumerable.Range( 6, Math.Max( 0, nIn - 6 ) ).ToList( ) );
            bool slice = ( chartKind == ChartKind.Slice ) || ( nIn < 2 );
            return ( Enumerable.Range( 0, nIn ).Where( i => ( i != kindInputX ) && ( ( i != kindInputY ) || slice ) ).ToList( ) );

        }   // end: FreeInputs

        /// <summary>
        /// Space on the right side of the window kept free for the sliders.
        /// </summary>
        double SliderSpace( bool large ) => ( large && ( FreeInputs( ).Count > 0 ) ) ? 245 : 0;

        /// <summary>
        /// One slider for every input that is not on an axle ( slice, heat map, surface, pair matrix ),
        /// at most 12. Moving one draws the plot again, the sliders stay.
        /// </summary>
        void AddSliders( Canvas target, double w, double h )
        {
            var free = FreeInputs( );
            if ( free.Count == 0 )
                return;
            int nIn = netInputs[ 0 ].Length;
            StackPanel panel = new( ) { Background = new SolidColorBrush( Color.FromArgb( 210, 255, 255, 255 ) ), Width = 230 };
            panel.Children.Add( new TextBlock { Text = "fixed inputs", FontWeight = FontWeights.Bold, Margin = new Thickness( 4 ) } );
            foreach ( int i in free.Take( 12 ) )
            {
                var range = InputRange( i );
                TextBlock label = new( ) { Text = $"in{i} = {Short( sliceValues[ i ] )}", Margin = new Thickness( 4, 2, 4, 0 ) };
                Slider slider = new( ) { Minimum = range.min, Maximum = range.max, Value = sliceValues[ i ], Margin = new Thickness( 4, 0, 4, 2 ),
                    IsEnabled = !kindLocked };
                int input = i;
                slider.ValueChanged += ( s, e ) =>
                {
                    if ( kindLocked )
                        return;
                    sliceValues[ input ] = e.NewValue;
                    label.Text = $"in{input} = {Short( e.NewValue )}";
                    if ( plotLayer != null )
                        DrawPlot( plotLayer, plotLayer.Width, plotLayer.Height, true );
                    ShowKind( drawArea, false );    // only the small chart, the window keeps its sliders
                };
                panel.Children.Add( label );
                panel.Children.Add( slider );

            }
            if ( free.Count > 12 )
                panel.Children.Add( new TextBlock { Text = $"( {free.Count - 12} more on the mean )", Margin = new Thickness( 4 ) } );
            Canvas.SetLeft( panel, w - 240 );
            Canvas.SetTop( panel, 30 );
            target.Children.Add( panel );

        }   // end: AddSliders

    }   // end: public partial class CanvasChart

}   // end: namespace MatrixFFN.Tools
