/* ====================================================================
   Licensed to the Apache Software Foundation (ASF) under one or more
   contributor license agreements.  See the NOTICE file distributed with
   this work for Additional information regarding copyright ownership.
   The ASF licenses this file to You under the Apache License, Version 2.0
   (the "License"); you may not use this file except in compliance with
   the License.  You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

using ILGPU.Runtime;
using ILGPU;
using ILGPU.Algorithms;
using System;
using System.Text;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// A text ( 'string' ) with a CPU-side and a GPU-side.
    /// On the GPU the text lies as UTF-8 bytes: a kernel can not
    /// work with 'string', but it can walk through bytes ( e.g. a
    /// regex as state machine with 256 entries per state ).
    /// <para>Like with 'MatrixILGPU' you have to synchronize
    /// the CPU-side to your convenience.</para>
    /// <para>Positions on the GPU are byte positions: 'CharIndex'
    /// turns them into positions in 'value'.</para>
    /// <para>It uses the 'Context', 'Device' and 'Accelerator' shared
    /// with 'MatrixILGPU'.</para>
    /// </summary>
    public class String_ILGPU : IDisposable
    {
        /// <summary>
        /// created on: 17.12.26
        /// last edit: 17.12.26
        /// </summary>
        public Version version = new("0.1.3");

        /// <summary>
        /// ILGPU: highest level is the 'Context' ( GPU [ 0, ... ] )
        /// </summary>
        Context context;
        /// <summary>
        /// ILGPU: 'Context' is dependent of the 'Device' ( GPU, Emulation )
        /// </summary>
        Device device;
        /// <summary>
        /// ILGPU: working process on the device
        /// </summary>
        Accelerator accelerator;

        /// <summary>
        /// the text on the CPU-side
        /// </summary>
        public string value;
        /// <summary>
        /// the UTF-8 bytes of the last synchronization ( basis for 'CharIndex' )
        /// </summary>
        byte[ ] bytes;
        /// <summary>
        /// number of the used bytes on the GPU-side
        /// </summary>
        int byteLength;
        /// <summary>
        /// ILGPU: the GPU-side of 'value' as UTF-8 bytes;
        /// at least 1 byte, it grows if a longer text comes
        /// </summary>
        MemoryBuffer1D<byte, Stride1D.Dense> valueIl;
        /// <summary>
        /// 'Dispose' was called: the GPU-side is freed
        /// </summary>
        bool isDisposed;

        // -----------------------------------        the constructors

        /// <summary>
        /// parameterless constructor, the text is empty
        /// </summary>
        public String_ILGPU( )
        {
            // ILGPU: the engine shared with 'MatrixILGPU'
            context = MatrixILGPU.sharedContext ??= Context.Create( b => b.Default( ).EnableAlgorithms( ) );
            device = MatrixILGPU.sharedDevice ??= MatrixILGPU.deviceChoice.ChooseDevice( context );
            accelerator = MatrixILGPU.sharedAccelerator ??= device.CreateAccelerator( context );

            value = "";
            bytes = Array.Empty<byte>( );
            // creation of the data object on the GPU
            valueIl = accelerator.Allocate1D<byte>( 1 );
            SynchronizeGPU( );

        }   // end: String_ILGPU ( constructor )

        /// <summary>
        /// constructor with a starting text
        /// </summary>
        /// <param name="inValue">the text ( null counts as empty )</param>
        public String_ILGPU( string inValue )
        {
            // ILGPU: the engine shared with 'MatrixILGPU'
            context = MatrixILGPU.sharedContext ??= Context.Create( b => b.Default( ).EnableAlgorithms( ) );
            device = MatrixILGPU.sharedDevice ??= MatrixILGPU.deviceChoice.ChooseDevice( context );
            accelerator = MatrixILGPU.sharedAccelerator ??= device.CreateAccelerator( context );

            value = inValue ?? "";
            bytes = Array.Empty<byte>( );
            // creation of the data object on the GPU
            valueIl = accelerator.Allocate1D<byte>( Math.Max( 1, Encoding.UTF8.GetByteCount( value ) ) );
            SynchronizeGPU( );

        }   // end: String_ILGPU ( constructor )

        // ---------------------------------------      GPU-side for the kernels

        /// <summary>
        /// number of the UTF-8 bytes on the GPU-side
        /// </summary>
        public int ByteLength
        {
            get { return ( byteLength ); }

        }   // end: ByteLength

        /// <summary>
        /// ILGPU: the GPU-side as parameter for a kernel,
        /// exactly 'ByteLength' bytes
        /// </summary>
        internal ArrayView1D<byte, Stride1D.Dense> View
        {
            get
            {
                ObjectDisposedException.ThrowIf( isDisposed, this );
                return ( valueIl.View.SubView( 0, byteLength ) );
            }

        }   // end: View

        // ---------------------------------------      positions

        /// <summary>
        /// Turns a byte position of the GPU-side into the position
        /// in 'value' ( counted in 'char' like 'string' does ).
        /// Basis is the last synchronization.
        /// </summary>
        /// <param name="byteIndex">byte position [ 0, ByteLength ]</param>
        /// <returns>position in 'value'</returns>
        public int CharIndex( int byteIndex )
        {
            if ( ( byteIndex < 0 ) || ( byteIndex > byteLength ) )
                throw new ArgumentOutOfRangeException( nameof( byteIndex ),
                    $"String_ILGPU.CharIndex: byte position {byteIndex} is outside [ 0, {byteLength} ]." );
            return ( Encoding.UTF8.GetCharCount( bytes, 0, byteIndex ) );

        }   // end: CharIndex

        // ---------------------------------------      Synchronize's

        /// <summary>
        /// For the speed you have to synchronize manually:
        /// GPU-side to the CPU-side.
        /// Bytes that are no valid UTF-8 become '�'.
        /// </summary>
        public void SynchronizeCPU( )
        {
            ObjectDisposedException.ThrowIf( isDisposed, this );
            byte[ ] temp = new byte[ byteLength ];
            if ( byteLength > 0 )
                valueIl.View.SubView( 0, byteLength ).CopyToCPU( temp );
            bytes = temp;
            value = Encoding.UTF8.GetString( bytes );

        }   // end: SynchronizeCPU

        /// <summary>
        /// For the speed you have to synchronize manually:
        /// CPU-side to the GPU-side.
        /// A longer text gets a new, bigger GPU-side.
        /// </summary>
        public void SynchronizeGPU( )
        {
            ObjectDisposedException.ThrowIf( isDisposed, this );
            bytes = Encoding.UTF8.GetBytes( value ?? "" );
            if ( bytes.Length > valueIl.Length )
            {   // the text does not fit: new GPU-side, the old one is freed
                valueIl.Dispose( );
                valueIl = accelerator.Allocate1D<byte>( bytes.Length );
            }   // end: the text does not fit
            byteLength = bytes.Length;
            if ( byteLength > 0 )
                valueIl.View.SubView( 0, byteLength ).CopyFromCPU( bytes );

        }   // end: SynchronizeGPU

        // ---------------------------------------      Dispose

        /// <summary>
        /// Frees the GPU-side. Afterwards only 'value' and 'CharIndex'
        /// may be used. The shared 'Accelerator' stays.
        /// A second call does nothing.
        /// </summary>
        public void Dispose( )
        {
            if ( isDisposed )
                return;
            isDisposed = true;
            valueIl.Dispose( );

        }   // end: Dispose

    }   // end: class String_ILGPU

}   // end: namespace MatrixFFN.Tools
